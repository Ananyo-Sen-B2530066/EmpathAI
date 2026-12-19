"""Local LangGraph workflow: recognize, contextualize, locate evidence, recommend."""
import json
import re
from functools import cached_property
from pathlib import Path
from typing import TypedDict

import torch
from langgraph.graph import END, START, StateGraph
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

from .causes import MODEL, rank
from .graph import EmotionNet, conversation, peak, topics
from .recognition import LABELS, Recognizers, TEXT, UI_MODELS, runtime_dir, snapshot, uses_av, verify_bundle

INTENTS = {"complaint": "The speaker complains about a problem.",
           "request": "The speaker asks for help or information.",
           "assistance": "The speaker offers assistance or an explanation.",
           "acknowledgment": "The speaker acknowledges or thanks someone."}


class State(TypedDict, total=False):
    rows: list
    path: str
    video: bool
    graph: object
    events: list
    draft: str
    use_llm: bool


class Assistant:
    def __init__(self, model_dir=None):
        model_dir = runtime_dir() if model_dir is None else Path(model_dir)
        self.models = {}
        encoder = None
        if uses_av(model_dir):
            verify_bundle(model_dir, ("fusion.pt", "gnn.pt"))
        for name in ("fusion", "gnn"):
            path = model_dir/f"{name}.pt"
            if path.exists():
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                if tuple(ckpt["labels"]) != LABELS or encoder not in (None, ckpt["text_model"]):
                    raise ValueError("Incompatible fusion and graph checkpoints")
                encoder = ckpt["text_model"]
                model = EmotionNet(name == "gnn", hidden=ckpt.get("hidden", 32))
                model.load_state_dict(ckpt["weights"])
                self.models[name] = model.eval()
        if model_dir.resolve() == UI_MODELS.resolve() or uses_av(model_dir):
            if len(self.models) != 2 or encoder != (UI_MODELS/"text.safetensors").as_posix():
                raise ValueError("Incomplete MELD UI bundle. Restore it or set EMPATH_MODELS=models/research.")
        self.recognizers = Recognizers(encoder or TEXT, model_dir=model_dir)
        flow = StateGraph(State)
        for step in (self.recognize, self.context, self.evidence, self.recommend):
            flow.add_node(step.__name__, step)
        flow.add_edge(START, "recognize")
        flow.add_edge("recognize", "context")
        flow.add_edge("context", "evidence")
        flow.add_edge("evidence", "recommend")
        flow.add_edge("recommend", END)
        self.flow = flow.compile()

    @cached_property
    def nli(self):
        path = snapshot("cross-encoder/nli-deberta-v3-xsmall",
                        allow_patterns=["*.json", "model.safetensors", "spm.model"])
        return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()

    @cached_property
    def llm(self):
        path = snapshot("google/flan-t5-small", allow_patterns=["*.json", "model.safetensors", "spiece.model"])
        return AutoTokenizer.from_pretrained(path), AutoModelForSeq2SeqLM.from_pretrained(path).eval()

    @torch.inference_mode()
    def recognize(self, state):
        rows = []
        for item in state["rows"]:
            row = dict(item)
            text = row["text"]
            row["features"] = self.recognizers.extract(text, state.get("path"), row.get("start", 0),
                                                      row.get("end"), state.get("video", False))
            tok, model = self.nli
            pairs = tok([text]*len(INTENTS), list(INTENTS.values()), padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
            logits = model(**pairs).logits[:, model.config.label2id["entailment"]]
            row["intent"] = list(INTENTS)[logits.argmax().item()]
            scores = row["features"]["text"]
            row["sentiment"] = "unavailable" if not scores else max({
                "negative": sum(scores[LABELS.index(k)] for k in ("anger", "disgust", "sadness", "fear")),
                "positive": scores[3], "neutral": scores[4], "ambiguous": scores[6]}.items(), key=lambda p: p[1])[0]
            rows.append(row)
        return {"rows": rows}

    @torch.inference_mode()
    def context(self, state):
        rows = state["rows"]
        graph, data = conversation(rows)
        for i, row in enumerate(rows):
            available = [v for v in row["features"].values() if v]
            row["mean"] = [sum(c)/len(available) for c in zip(*available)] if available else None
        for name, model in self.models.items():
            for row, probs in zip(rows, model(data).softmax(-1).tolist(), strict=True):
                row[name] = probs
        return {"rows": rows, "graph": graph}

    def evidence(self, state):
        rows, events, previous = state["rows"], [], {}
        cause_model = json.loads(MODEL.read_text()) if MODEL.exists() else None
        for i, row in enumerate(rows):
            scores = row.get("gnn", row.get("fusion", row["mean"]))
            if not scores:
                continue
            pressure = sum(scores[LABELS.index(k)] for k in ("anger", "disgust", "fear", "sadness"))
            prior = previous.get(row["speaker"]) if row["speaker"] != "Unknown" else None
            previous[row["speaker"]] = pressure
            if row["speaker"].lower() in ("agent", "representative"):
                continue
            handoff = re.search(r"\b(?:want|need|speak to|talk to|ask for)\s+(?:(?:a|the|your)\s+)?(?:supervisor|manager)\b",
                                row["text"], re.I)
            cue = handoff or row["intent"] == "complaint" or (pressure >= .5 and prior is not None and pressure-prior >= .15)
            if not cue:
                continue
            sources = [j for _, j in rank(rows, i, cause_model)[:2]] if cause_model else [i]
            reason = "requested supervisor" if handoff else ("complaint" if row["intent"] == "complaint" else "rising negative emotion score")
            events.append({"turn": i+1, "cue": reason,
                           "emotion": peak(scores), "possible_context": [
                               dict(turn=j+1, quote=rows[j]["text"], topics=topics(rows[j]["text"])) for j in sources]})
        return {"events": events}

    @torch.inference_mode()
    def recommend(self, state):
        events = state["events"]
        if not events:
            return {"draft": "Ask whether the issue has been resolved or further help is needed."}
        event = events[-1]
        action = f"Review turn {event['turn']}; acknowledge the concern and confirm the next step."
        if state.get("use_llm", True):
            tokenizer, model = self.llm
            quotes = " ".join(ctx["quote"] for ctx in event["possible_context"])
            # Constrain the local language model to feasible actions; a free-form
            # generation can invent a payment policy or claim work was completed.
            actions = ["Ask the customer which outcome would resolve the issue.",
                       "Summarize the concern and check that you understood it correctly."]
            suggestions = {"billing": "Check the disputed charge against the invoice with the customer.",
                           "access": "Ask which account recovery step failed.",
                           "delivery": "Review the tracking history and confirm the expected delivery date.",
                           "service": "Ask whether the customer would like the handoff process explained."}
            for topic in topics(quotes):
                actions.append(suggestions[topic])
            if event["cue"] == "requested supervisor":
                actions = ["Confirm the request for a supervisor and explain the handoff process.",
                           "Offer to summarize the issue for the supervisor before the transfer."]
            choices = "\n".join(f"{chr(65+i)}: {v}" for i, v in enumerate(actions))
            prompt = (f"Support conversation: {quotes}\nObserved cue: {event['cue']}."
                      f"\nWhich next step best helps the customer?\n{choices}\nAnswer with a letter:")
            tokens = tokenizer(prompt, truncation=True, max_length=512, return_tensors="pt")
            start = torch.tensor([[model.config.decoder_start_token_id]])
            logits = model(**tokens, decoder_input_ids=start).logits[0, -1]
            letters = [tokenizer.encode(chr(65+i), add_special_tokens=False)[0] for i in range(len(actions))]
            action = f"Review turn {event['turn']}. {actions[logits[letters].argmax().item()]}"
        return {"draft": action}
