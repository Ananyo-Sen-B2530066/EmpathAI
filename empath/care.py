"""Customer-facing agent. Only authored passages may supply service facts."""
from copy import deepcopy
import os
import re
from threading import Lock
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
import torch

from .graphrag.engine import GraphKnowledge
from .graphrag.dialogue import DialogueIndex
from .graphrag.graph import entity_id
from .graphrag.evidence import contextual_entities, evidence_options, supported_draft, verify_response
from .graphrag.memory import manage_conversation, prepare_handoff
from .graphrag.tone import (
    calibrate_text_only, derive_emotion_state, format_reply, plan_tone, verify_style)
from .replies import api_reply, draft_grounded, local_reply
from .workflow import Assistant


class Turn(TypedDict, total=False):
    case: dict
    text: str
    segments: list
    path: str
    video: bool
    intent: str
    hit: str | None
    action: str
    source: dict | None
    reply: str
    model_used: str
    defer_insights: bool
    retrieval: dict
    evidence: list
    dialogue_source: dict
    speech_cue: list | None
    emotion_state: dict
    tone: dict
    base_reply: str
    style: dict | None
    reference_supplied: bool


def is_bare_no(text):
    return bool(re.fullmatch(r"(?:no|nope|nah|no thanks|no thank you)[.! ]*", text.strip(), re.I))


def declines_offer(text):
    """A refusal of the human offer, not a report that a step failed."""
    t = text.casefold().replace("’", "'").strip(" .!")
    if not re.match(r"^(?:no|nope|nah|not now|no thanks|no thank you|that'?s all)\b", t):
        return False
    if re.search(r"\b(?:didn'?t|did not|doesn'?t|does not|not working|still|helped|answer|solve|fix)\b", t):
        return False
    return bool(re.fullmatch(
        r"(?:no|nope|nah|no thanks|no thank you|not now|that'?s all)"
        r"(?:[, ]+(?:thanks|thank you|that'?s (?:all|fine|okay)|i'?m (?:fine|good|okay)|"
        r"(?:i )?(?:don'?t|do not) need (?:it|that|one|help|a human(?: representative)?|a representative)"
        r"(?: (?:right now|now|thanks))?|not right now|it'?s (?:fine|okay)))*", t)
        or re.search(r"^(?:no|nope)\b.*\b(?:i )?(?:don'?t|do not) need (?:it|that|one|help|a human|a representative)\b", t) is not None)


def extract_reference(text):
    """Find an order/invoice reference while ignoring unrelated numbers."""
    token = r"([a-z]{0,6}-?\d[a-z0-9-]{2,})"
    match = re.search(
        r"\b(?:order|invoice|reference|ref)\s*(?:(?:number|no\.?|ref|reference|id)\s*)?"
        r"(?:is|was|:|-|#)?\s*" + token + r"\b", text, re.I)
    if match and sum(ch.isdigit() for ch in match[1]) >= 3:
        return match[1]
    return None


def recognize_intent(text):
    t = text.lower().replace("’", "'")
    if re.fullmatch(r"(?:(?:hi|hey|hello)[ ,!?.]*)?(?:can you hear me|are you there|hello|hi|hey)[ ,!?.]*", t):
        return "check_in"
    if re.fullmatch(r"(?:ok(?:ay)?|got it|all right|give me a (?:second|minute)|one moment)[ .!]*", t):
        return "acknowledge"
    if re.search(r"\b(?:what|which|remind me).*\b(?:reference|order number|invoice number)\b.*\b(?:gave|mentioned|said|shared|earlier)\b", t):
        return "recall"
    if re.search(r"\b(fraud|stolen card|unauthori[sz]ed (?:purchase|charge)|account (?:was )?hacked)\b", t):
        return "sensitive"
    if re.search(r"\b(?:please |can you |i want (?:you to )?)?(?:cancel my order|issue (?:me )?a refund|refund my (?:order|payment)|approve my refund)\b", t) and not re.search(r"\b(?:not|don't|how|policy)\b", t):
        return "authorization"
    person = r"(?:human(?: agent)?|representative|supervisor|live agent|real person)"
    request = rf"(?:connect|transfer|talk|speak|want|need|request|ask for|pass me).{{0,28}}\b{person}\b"
    if (re.search(request, t) or re.fullmatch(rf"(?:a )?{person}(?: please)?[.! ]*", t)) and not re.search(r"\b(?:don't|do not|without)\s+(?:want|need|a human|a representative)", t):
        return "handoff"
    if re.search(r"\b(confused|don't understand|do not understand|what do you mean|explain that|say that again)\b", t):
        return "explain"
    if t.strip(".! ") in ("no", "not yet", "same problem") or re.search(r"\b(still|again|didn't (?:help|work|answer|fix|solve|resolve|go through|complete|succeed)|(?:did|does) not (?:work|help|answer|fix|solve|resolve|go through|complete|succeed)|doesn't (?:work|help|resolve|go through)|(?:isn't|is not|wasn't|was not|hasn't|has not|haven't|have not)\s+(?:been\s+)?(?:working|fixed|resolved|solved|sorted|completed?|gone through|processed|settled|successful)|not (?:yet )?(?:working|fixed|resolved|solved|sorted|helpful|completed?|gone through|processed|settled|successful)|unsatisfied|frustrated|already tried|no luck|no email)\b", t):
        return "unresolved"
    if re.fullmatch(
            r"(?:(?:yes|ok|okay|sure|thanks|thank you|no|great|good|perfect|nice|no need)[, ]+)?(?:"
            r"(?:it|that)(?: (?:really|actually|did|does))? ?(?:help(?:ed|s)?(?: me)?|work(?:ed|s|ing)?)(?: now)?|"
            r"(?:it|that) (?:fixed|solved|resolved) (?:it|the (?:problem|issue|error))|"
            r"(?:it|that)(?:'s| is| was)? (?:working|fixed|resolved|sorted|completed?|successful|done)(?: now)?|"
            r"(?:(?:the|my|this) )?(?:problem|issue|error|case|matter|payment|transaction|charge|debit|order|refund)"
            r"(?:'s| is| was| has| have| had| seems| looks)? (?:been )?(?:now )?"
            r"(?:working|fixed|resolved|solved|sorted|okay|fine|completed?|done|successful|settled|processed|cleared|"
            r"gone through|went through|come through|succeeded)(?: now)?|"
            r"(?:it|that) answer(?:s|ed) (?:my|the) question|"
            r"(?:it|that) did(?: it)?|"
            r"that's (?:right|correct)|exactly|"
            r"(?:it|that) did the trick|"
            r"problem solved|sorted|all (?:good|sorted|fixed|resolved|set|done)(?: now)?|that's (?:it|great|perfect)|"
            r"great[, ]+(?:thanks|thank you)|fixed|resolved|solved"
            r")[,!. ]*(?:(?:thanks|thank you)[.! ]*)?", t):
        return "resolved"
    if re.fullmatch(r"(?:yes|sure|ok|okay|please|go ahead)(?:[, ]+(?:please|do|do it|go ahead))*[.! ]*", t):
        return "affirm"
    if re.search(r"\b(next step|what next|then what|what now|i did that|done that)\b", t):
        return "next"
    return "question"


class Care:
    def __init__(self, directory="knowledge", demo=None):
        self.kb = GraphKnowledge(directory)
        self.dialogue = DialogueIndex(self.kb, lambda: self.analyst.nli)
        self.demo = os.getenv("EMPATH_MODE") == "demo" if demo is None else demo
        self.emotion_mode = os.getenv("EMPATH_EMOTION", "auto").strip().lower()
        self.emotion_enabled = self.emotion_mode not in ("off", "0", "false", "no")
        self.demo_text_emotion = self.emotion_mode in ("on", "text", "demo")
        self._analyst_lock = Lock()
        graph = StateGraph(Turn)
        stages = [self.receive, self.classify, self.retrieve, self.history, self.insights,
                  self.emotion, self.decide, self.generate, self.verify, self.update]
        previous = START
        for stage in stages:
            graph.add_node(stage.__name__, stage)
            graph.add_edge(previous, stage.__name__)
            previous = stage.__name__
        graph.add_edge(previous, END)
        self.flow = graph.compile()

    @property
    def analyst(self):
        # Shared by the reply worker and the analysis worker during live calls.
        with self._analyst_lock:
            if "analyst" not in self.__dict__:
                self.__dict__["analyst"] = Assistant()
            return self.__dict__["analyst"]

    def respond(self, case, text, segments=None, path=None, video=False, *,
                defer_insights=False, speech_cue=None):
        if case["status"] == "resolved":
            raise ValueError("Start a new conversation to ask another question.")
        if not text or not text.strip():
            raise ValueError("No message was found. Type your question or upload a recording with speech.")
        if len(text) > 16000:
            raise ValueError("Please send a shorter message (up to 16,000 characters).")
        text=re.sub(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)", "[number withheld]", text)
        state = self.flow.invoke(dict(case=deepcopy(case), text=text.strip(), segments=segments or [], path=path, video=video,
                                      defer_insights=defer_insights, speech_cue=speech_cue))
        return state["case"]

    def receive(self, s):
        case = s["case"]
        case["messages"].append(dict(role="customer", text=s["text"]))
        return {"case": case}

    def classify(self, s):
        return {"intent": recognize_intent(s["text"])}

    def retrieve(self, s):
        corrected = re.split(r"\b(?:i meant|i mean|correction[:,]?)\s+", s["text"], flags=re.I)[-1]
        case = s["case"]
        previous = case["messages"][-2] if len(case["messages"]) >= 2 else {}
        context = contextual_entities(case,corrected)
        result=self.kb.hybrid_retrieve(corrected,context)
        hit=self.kb.route(corrected,result)
        if case["status"]=="open" and not context and hit!="payment-discrepancy" and s["intent"] in ("question","affirm","unresolved"):
            source,edges = self.dialogue.retrieve(corrected, previous, hit)
            if source:
                result["edges"].extend(edges)
                if source["metadata"]["category"]=="dialogue":
                    return {"hit":source["document_id"],"dialogue_source":source,"retrieval":result}
                if source["document_id"]=="investigation":
                    context=["CustomerIssue:payment discrepancy"]
                    expanded=self.kb.hybrid_retrieve(corrected,context)
                    expanded["edges"].extend(edges)
                    result=expanded
                else:
                    hit=source["issue"]
            elif (not hit and previous.get("source") and case["failures"]<1
                  and not (case["offered"] and s["intent"]=="affirm")):
                last = previous["source"]
                if self.dialogue.questions.get(last["ref"]) and s["intent"] in ("affirm","unresolved"):
                    return {"hit":None,"dialogue_source":self.kb.by_ref[last["ref"]],"retrieval":result}
        if s["intent"] not in ("handoff","authorization","sensitive","resolved"):
            if hit=="payment-discrepancy" or context:
                return {"hit":"payment-discrepancy","retrieval":result,"intent":"payment_investigation"}
            if s["case"]["issue"]=="signin" and re.search(r"\binvalid credentials\b",corrected,re.I):
                hit="signin"
            if re.search(r"\bmy account (?:is not|isn't) opening\b",corrected,re.I):
                return {"hit":"signin","retrieval":result,"intent":"access_clarification"}
        return {"hit":hit,"retrieval":result}

    def history(self, s):
        case = s["case"]
        if case["status"] != "open" or s["intent"] in ("check_in", "acknowledge"):
            return {"case": case, "reference_supplied": False}
        reference = extract_reference(s["text"])
        if reference:
            case["reference"] = reference
        hit = s["hit"]
        # Installing a new FAQ topic replaces the old guidance; a bare
        # recognition retry reuses the pending dialogue question.
        if s.get("dialogue_source"):
            new_topic = True
        else:
            new_topic = s["intent"] in ("question","access_clarification","payment_investigation") or (not case["issue"] and s["intent"] == "unresolved")
        if hit and hit != case["issue"] and (new_topic or s.get("dialogue_source")):
            case.update(issue=hit, steps=[], failures=0, offered=False)
        last = [m["text"].casefold() for m in case["messages"] if m["role"] == "customer"]
        words = re.findall(r"[a-z0-9']+", s["text"].lower())
        phrase_repeated = any(words[i:i+n] == words[i+n:i+2*n]
                              for n in (2, 3)
                              for i in range(max(0, len(words)-2*n+1)))
        repeated = (len(last)>1 and last[-1] in last[:-1]) or phrase_repeated
        case["repeat"] = repeated
        prior = next((m for m in reversed(case["messages"][:-1]) if m["role"] == "assistant"), {})
        declined = bool(case.get("offered")) and declines_offer(s["text"])
        failed_turn = (s["intent"] == "unresolved" and not s.get("dialogue_source") and not declined
                       and not (is_bare_no(s["text"]) and prior.get("action") in ("decline", "clarify")))
        if failed_turn or repeated:
            case["failures"] += 1
        return {"case": case, "reference_supplied": reference is not None}

    def insights(self, s):
        case = s["case"]
        if s.get("defer_insights"):
            case["analysis_note"] = ("Model analysis disabled in demo mode." if self.demo else
                                     "Live replies use the current transcript and timely speech cues. Full analysis may arrive later.")
            return {"case": case}
        new = s["segments"] or [dict(text=s["text"], speaker="Customer")]
        if self.demo:
            case["analysis_note"] = (
                "Full transcript analysis disabled in demo mode; response-side text emotion only."
                if self.demo_text_emotion and self.emotion_enabled else
                "Model analysis disabled in demo mode.")
            return {"case": case}
        try:
            analyst = self.analyst
            # Include intervening assistant and human messages as context, but
            # don't re-decode recordings or re-classify earlier customer turns.
            previous = case.get("analyzed_messages", 0)
            pending = case["messages"][previous:-1]
            history = [dict(speaker="Agent" if m["role"] != "customer" else "Customer", text=m["text"]) for m in pending]
            rows = list(case["rows"])
            if history:
                rows.extend(analyst.recognize(dict(rows=history))["rows"])
            rows.extend(analyst.recognize(dict(rows=new, path=s["path"], video=s["video"]))["rows"])
            context = analyst.context(dict(rows=rows))
            events = analyst.evidence(context)["events"]
            case.update(rows=rows, events=events, recommendation=analyst.recommend(dict(events=events, use_llm=False))["draft"],
                        analyzed_messages=len(case["messages"]), analysis_note="")
        except (OSError, RuntimeError, ValueError) as exc:
            case["analysis_note"] = f"Model analysis unavailable: {type(exc).__name__}. Text support remains active."
        return {"case": case}

    def text_emotion_distribution(self, text):
        """Synchronous text-only cue for live voice and opt-in demo mode."""
        if not self.emotion_enabled:
            return None
        if self.demo and not self.demo_text_emotion:
            return None
        try:
            raw = self.analyst.recognizers.text(text)
        except (OSError, RuntimeError, ValueError):
            return None
        return calibrate_text_only(raw) if raw is not None else None

    def emotion(self, s):
        case = s["case"]
        if not self.emotion_enabled:
            state = {"label": "neutral", "model_emotion": "unavailable", "confidence": 0.0,
                     "modalities": [], "negative": False, "negative_score": 0.0,
                     "consecutive_negative": 0, "sustained_negative": False,
                     "trend": "steady", "explicit": False}
            tone = {"category": "neutral", "label": "neutral", "prefix": "",
                    "confidence": 0.0, "fallback": False}
            return {"emotion_state": state, "tone": tone}
        row = None
        rows = case.get("rows") or []
        if (not s.get("defer_insights") and rows
                and case.get("analyzed_messages") == len(case["messages"])):
            candidate = rows[-1]
            if (candidate.get("speaker", "").lower() not in ("agent", "representative")
                    and candidate.get("text") == s["text"]):
                row = candidate
        distribution = None
        features = (row or {}).get("features") or {}
        has_model_cue = bool(
            row and (row.get("gnn") or row.get("fusion") or row.get("mean")
                     or any(features.get(name) for name in ("text", "speech", "face"))))
        if not has_model_cue:
            distribution = self.text_emotion_distribution(s["text"])
            cue_features = {"text": distribution} if distribution is not None else {}
            if s.get("speech_cue"):
                cue_features["speech"] = s["speech_cue"]
            # Late cues stay in the analysis history. Only this utterance's
            # speech can corroborate or contradict its transcript.
            if cue_features:
                row = {"features": cue_features}
                distribution = None
        state = derive_emotion_state(
            s["text"], row=row, distribution=distribution, intent=s.get("intent"),
            history=case.get("emotion_history", []), failures=case.get("failures", 0),
            repeat=case.get("repeat", False))
        return {"emotion_state": state, "tone": plan_tone(state, case)}

    def decide(self, s):
        case, intent = s["case"], s["intent"]
        prior = next((m for m in reversed(case["messages"][:-1]) if m["role"]=="assistant"), {})
        if case["status"] in ("waiting", "agent"):
            return {"action": "relay"}
        accepts_offer = intent == "affirm" or s["text"].lower().strip(" .!") in ("ok", "okay", "all right")
        if intent in ("handoff", "sensitive", "authorization") or (case["offered"] and accepts_offer):
            return {"action": "ticket"}
        if intent in ("check_in", "acknowledge"):
            return {"action": intent}
        if intent == "resolved":
            return {"action": "resolve"}
        if case["offered"] and declines_offer(s["text"]):
            return {"action": "decline"}
        if is_bare_no(s["text"]) and prior.get("action") in ("decline", "clarify") and not s.get("dialogue_source"):
            return {"action": "clarify"}
        if case["failures"] >= 2:
            return {"action": "offer"}
        emotion = s.get("emotion_state") or {}
        if (intent not in ("resolved", "affirm") and case.get("failures", 0) >= 1 and not case["offered"]
                and emotion.get("sustained_negative")
                and emotion.get("confidence", 0) >= 0.60):
            return {"action": "offer"}
        if s.get("dialogue_source"):
            source = s["dialogue_source"]
            return {"action":source["section"], "source":source,"evidence":[source]}
        if intent == "recall":
            return {"action": "recall"}
        if intent=="access_clarification":
            return {"action":"ask_error"}
        if intent=="payment_investigation":
            bundle=s["retrieval"]
            steps=self.kb.related(bundle,"ISSUE_REQUIRES_TROUBLESHOOTING")
            policies=self.kb.related(bundle,"ISSUE_RELATES_TO_POLICY")
            escalation=self.kb.related(bundle,"ISSUE_REQUIRES_ESCALATION")
            if not steps or not policies or not escalation:
                return {"action":"unknown"}
            if case["steps"] and re.search(r"\b(posted|unverified|cannot verify|can't tell|not sure|unclear)\b",s["text"],re.I) and not re.search(r"\b(not|isn't) posted\b",s["text"],re.I):
                return {"action":"ticket","evidence":escalation}
            if case["steps"]:
                return {"action":"offer","evidence":escalation}
            return {"action":"graph_answer","source":steps[0],"evidence":[*policies,steps[0]]}
        if s["hit"] and s["hit"] not in self.kb.articles:
            sources=[self.kb.by_ref[r] for r in s["retrieval"]["refs"] if self.kb.by_ref[r]["document_id"]==s["hit"]]
            if sources:
                return {"action":"graph_answer","source":sources[0],"evidence":sources[:1]}
        if s.get("reference_supplied") and not s.get("dialogue_source") and s["hit"] in (None, case.get("issue")):
            if case.get("issue") in self.kb.articles and case.get("steps"):
                source = self.kb.by_ref.get(case["steps"][-1]) or self.kb.lookup(case["issue"], len(case["steps"]) - 1)
                if source:
                    return {"action": "reference", "source": source}
            elif not case.get("issue"):
                return {"action": "reference"}
        if intent == "explain" and prior.get("source"):
            return {"action":"explain", "source":prior["source"]}
        if prior.get("action") == "ask_payment_resolved" and intent in ("affirm","resolved"):
            return {"action":"resolve"}
        if case["steps"] and (intent == "resolved" or (intent == "affirm" and prior.get("action") == "answer")):
            return {"action": "resolve"}
        if case["failures"] >= 2:
            return {"action": "offer"}
        issue = s["hit"]
        if intent in ("next", "unresolved", "affirm") and case["issue"]:
            issue = case["issue"]
        if not issue:
            ambiguous = bool(re.fullmatch(r"(hi|hello|help|please help(?: me)?|i need help|i have (?:an issue|a problem)(?: with my (?:order|account))?|it doesn't work)[.!? ]*",
                                          s["text"].lower()))
            return {"action": "clarify" if ambiguous or intent == "unresolved" else "unknown"}
        step = len(case["steps"])
        source = self.kb.lookup(issue, step)
        if source:
            # Link even a short continuation ("what next?") to the active
            # issue, and ground the ordered FAQ step in its actual graph edge.
            seed = entity_id("CustomerIssue",self.kb.articles[issue]["title"])
            edges = self.kb.retrieve_graph_context([seed],1)
            paths = [e for e in edges if e["rel"]=="ISSUE_REQUIRES_TROUBLESHOOTING" and e["ref"]==source["ref"]]
            if paths:
                evidence = self.kb.by_ref[paths[0]["ref"]]
                bundle = {**s["retrieval"],"edges":paths}
                return {"action":"answer","source":source,"evidence":[evidence],"retrieval":bundle}
            return {"action":"unknown"}
        return {"action":"offer"}

    @torch.inference_mode()
    def choose(self, s, options):
        if not self.demo:
            history = "\n".join(m["text"][:240] for m in s["case"]["messages"][-3:])
            knowledge="\n".join(x["passage"] for x in s.get("evidence") or [s["source"]])
            prompt = (f"Conversation: {history}\nKnowledge: {knowledge}\n"
                      f"Write the best supported reply.\nA: {options[0]}\nB: {options[1]}")
            try:
                if os.getenv("EMPATH_MODE") == "api":
                    return api_reply(prompt, options), "configured API"
                return local_reply(self.analyst.llm, prompt, options), "local FLAN-T5"
            except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError):
                pass
        return options[0], "extractive fallback"

    @staticmethod
    def _generated(s, body, engine):
        reply, style = format_reply(s.get("action"), body, s.get("tone"))
        result = {"reply": reply, "base_reply": body, "model_used": engine}
        if style:
            result["style"] = style
        return result

    def generate(self, s):
        case, action = s["case"], s["action"]
        if action=="graph_answer" or (s.get("dialogue_source") and s.get("evidence")):
            if not self.demo and os.getenv("EMPATH_MODE") != "api":
                try:
                    draft = draft_grounded(self.analyst.llm,case["messages"],s["evidence"],s["retrieval"]["edges"])
                    if supported_draft(draft,s["evidence"],lambda: self.analyst.nli):
                        return self._generated(s, draft, "local FLAN-T5 (grounded draft)")
                except (OSError, RuntimeError, ValueError):
                    pass
            reply,engine=self.choose(s,evidence_options(s["evidence"]))
            return self._generated(s, reply, engine)
        if action == "explain":
            return self._generated(
                s, "Of course. Let’s focus on this step:\n\n"+s["source"]["passage"]+
                "\n\nWhich part would you like help with?", "cited clarification")
        if action == "recall":
            reply = ("You mentioned reference "+case["reference"]+"." if case.get("reference")
                     else "I haven’t found an order or invoice reference in this conversation.")
            return self._generated(s, reply, "conversation memory")
        if action == "reference":
            reference = case.get("reference", "")
            if s.get("source"):
                body = (f"Thanks — I’ve recorded reference {reference} for this request.\n\n"
                        f"{s['source']['passage']}\n\nWould you like me to pass this to a human representative?")
            else:
                body = f"Thanks — I’ve recorded reference {reference}. What issue would you like help with?"
            return self._generated(s, body, "conversation memory")
        if action == "answer":
            source = s["source"]
            passage = source["passage"]
            issue = self.kb.articles[source["issue"]]
            ending = ("Did that resolve it? If not, tell me what happened." if len(issue["steps"]) > 1
                      else "Does that answer your question?")
            reply, engine = self.choose(s, [f"{passage}\n\n{ending}", f"Here’s the guidance for {source['title'].lower()}:\n\n{passage}\n\n{ending}"])
            return self._generated(s, reply, engine)
        responses = {
            "ask_error":"What error message do you see when you try to sign in? Please leave out your password.",
            "check_in": "I’m here. What can I help you with?",
            "acknowledge": "Take your time. Let me know how it goes." if case["steps"] else "I’m listening. What would you like help with?",
            "clarify": "What are you trying to do, and what happens instead? For example, is this about signing in, billing, or a delivery?",
            "unknown": "I don’t have a reliable answer to that in the demo knowledge base. Would you like a human representative to review it?",
            "offer": "It sounds like this is still unresolved. Rather than repeat a step, would you like me to pass the conversation to a human representative?",
            "decline": "Understood — I won’t pass this to a representative. You can ask for a human at any time or tell me if there is anything else I can help with.",
            "ticket": "I’ve placed this conversation in the demo human-support queue with a summary. You can add details here while you wait.",
            "resolve": "Thanks for confirming. I’ll mark this conversation resolved.",
            "relay": ""}
        return self._generated(s, responses[action], "dialogue policy")

    def verify(self, s):
        base = s.get("base_reply", s.get("reply", ""))
        if not verify_style(s.get("style"), s.get("reply", "")):
            raise ValueError("Response tone frame is not approved.")
        if s.get("model_used")=="local FLAN-T5 (grounded draft)":
            # Content was checked before selection; independently validate the
            # original refs here just like the extractive generation path.
            if not s["evidence"] or not all(self.kb.valid(src) for src in s["evidence"]):
                raise ValueError("Draft cites missing knowledge.")
            return {}
        if (s["action"]=="graph_answer" or s.get("dialogue_source")) and s.get("evidence") and not verify_response(self.kb,base,s["evidence"],evidence_options(s["evidence"])):
            raise ValueError("Graph answer does not match its approved evidence.")
        if s["action"] in ("answer", "explain"):
            src = s["source"]
            if not self.kb.valid(src) or src["passage"] not in base:
                raise ValueError("The response could not be verified against its source.")
        return {}

    def update(self, s):
        case, action = s["case"], s["action"]
        case["last_intent"] = s["intent"]
        if s.get("emotion_state"):
            state = dict(s["emotion_state"])
            case["emotion_state"] = state
            history = list(case.get("emotion_history", []))
            history.append({
                "label": state.get("label", "neutral"),
                "confidence": state.get("confidence", 0.0),
                "negative": bool(state.get("negative")),
                "negative_score": state.get("negative_score", 0.0),
                "consecutive_negative": state.get("consecutive_negative", 0),
                "sustained_negative": bool(state.get("sustained_negative")),
                "trend": state.get("trend", "steady")})
            case["emotion_history"] = history[-8:]
        if s.get("style") and s["style"].get("prefix"):
            case["last_tone_prefix"] = s["style"]["prefix"]
        case["offered"] = action in ("unknown", "offer", "checkout_review") or (
            action == "reference" and bool(s.get("source")))
        if s.get("dialogue_source") and action in s["dialogue_source"]["metadata"].get("offers_review",[]):
            case["offered"] = True
        if action == "relay":
            return {"case": case}
        memory=manage_conversation(case,s)
        msg = dict(role="assistant", text=s["reply"], action=action, engine=s["model_used"])
        if s.get("style"):
            msg["style"] = s["style"]
        if s.get("evidence"):
            msg.update(evidence=s["evidence"],paths=s["retrieval"]["edges"])
        if s.get("dialogue_source") and s.get("action") == s["dialogue_source"]["section"]:
            msg["source"]=s["dialogue_source"]
        if action in ("answer","graph_answer"):
            msg["source"] = s["source"]
            case["steps"].append(s["source"]["ref"])
        elif action in ("explain","reference") and s.get("source"):
            msg["source"] = s["source"]
        elif action == "ticket":
            reason = "affirm" if s["intent"] == "acknowledge" else s["intent"]
            case["ticket"] = prepare_handoff(case, reason)
            case["status"] = "waiting"
            msg["text"] += " Reference: "+case["ticket"]["id"]
        elif action == "resolve":
            case["status"] = "resolved"
        case["messages"].append(msg)
        memory["status"]=case["status"]
        return {"case": case}

    def resume(self, case):
        """Withdraw an unclaimed handoff and answer the latest queued question once."""
        if case["status"] != "waiting":
            raise ValueError("This case is no longer waiting. Refresh to see the latest reply.")
        case = deepcopy(case)
        case.setdefault("past_tickets", []).append(case["ticket"])
        case.update(status="open", ticket=None, offered=False)
        if case["messages"][-1]["role"] == "customer":
            pending = case["messages"].pop()
            note = case.get("analysis_note", "")
            updated = self.respond(case, pending["text"], defer_insights=True)
            updated["messages"][len(case["messages"])] = pending
            updated["analysis_note"] = note
            return updated
        case["messages"].append(dict(role="assistant", text="I’m back. What would you like help with?"))
        return case
