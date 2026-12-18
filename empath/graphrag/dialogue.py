"""Link an utterance to approved evidence in the context of the last question."""
import re
import numpy as np
import torch

from .vectors import encoder, generate_embeddings


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("’","'")))


class DialogueIndex:
    def __init__(self, kb, nli):
        self.kb = kb
        self.nli = nli
        self.entries = {}
        self.questions = {}
        self.legacy_actions = {}
        self.faq_examples = {key:list(article["queries"]) for key,article in kb.articles.items()}
        cues = set()
        for chunk in kb.records:
            meta, section = chunk["metadata"], chunk["section"]
            if meta["category"] != "dialogue":
                continue
            self.legacy_actions[section] = chunk["ref"]
            if section in meta.get("entry", {}):
                self.entries[chunk["ref"]] = meta["entry"][section]
            self.questions[chunk["ref"]] = meta.get("answers", {}).get(section, {})
        for mapping in [self.entries, *self.questions.values()]:
            for examples in mapping.values():
                cues.update(examples)
        # Compare new dialogue topics against the incumbent FAQ's own intent,
        # rather than treating an invoice keyword as a veto on a correction.
        for branches in self.questions.values():
            for ref,examples in branches.items():
                target = kb.by_ref[ref]
                if target["metadata"]["category"]=="FAQ":
                    self.faq_examples[target["issue"]].extend(examples)
        for examples in self.faq_examples.values():
            cues.update(examples)
        texts = sorted(cues)
        self.vectors = dict(zip(texts, generate_embeddings(texts,kb.model,kb.path.parent/"embeddings.sqlite"))) if texts else {}

    @torch.inference_mode()
    def match(self, text, mapping, threshold, conditions=None):
        if not mapping:
            return None
        words = normalized(text)
        for ref,examples in mapping.items():
            if any(words == normalized(example) for example in examples):
                return ref
        if conditions:
            # Similarity alone often confuses "debited" with "not debited".
            # Compare the answer with the meanings of the reachable branches.
            refs = list(mapping)
            tokenizer,model = self.nli()
            inputs = tokenizer([text]*len(refs), [conditions[r] for r in refs],
                               padding=True,truncation=True,max_length=256,return_tensors="pt")
            probabilities = model(**inputs).logits.softmax(-1)[:,model.config.label2id["entailment"]]
            ranking = sorted(zip(probabilities.tolist(),refs),reverse=True)
            top,ref = ranking[0]
            return ref if top>=.65 and (len(ranking)==1 or top-ranking[1][0]>=.20) else None
        vec = encoder(self.kb.model)[0].encode(text,normalize_embeddings=True)
        ranks = sorted(((max(float(np.dot(vec,self.vectors[e])) for e in examples),ref)
                        for ref,examples in mapping.items()),reverse=True)
        best,ref = ranks[0]
        margin = best - ranks[1][0] if len(ranks)>1 else best
        return ref if best >= threshold and margin >= .06 else None

    @staticmethod
    def topic_cue(text):
        """A new issue or correction, as opposed to a bare yes/no continuation."""
        return re.search(r"\b(?:invoice|receipt|statement|bill|billing|payment|charge|refund|order|"
                         r"delivery|track|sign|password|account|wrong|incorrect|mismatch|different|"
                         r"amount|total|item|copy|download|pdf)\b",text,re.I) is not None

    @staticmethod
    def vague_mismatch(text):
        """A broad "wrong invoice" phrase, not yet a specific discrepancy."""
        broad = re.search(r"\b(?:wrong|incorrect)\b.*\binvoice\b|\binvoice\b.*\b(?:wrong|incorrect)\b",text,re.I)
        unclear = re.search(r"\b(?:not sure|don't know|do not know|unclear|what do you mean|how can i tell)\b",text,re.I)
        specific = re.search(r"\b(?:different|amount|total|item|order reference|someone else|belongs)\b",text,re.I)
        return bool((broad or unclear) and not specific)

    @staticmethod
    def vague_payment(text):
        """A restated payment problem, not yet a charge or failed-payment choice."""
        words = normalized(text)
        broad = bool(re.search(r"\bpayment\s+(?:issue|problem)\b",text,re.I)
                     or words in ("payment", "a payment", "payment issue", "payment problem"))
        specific = re.search(r"\b(?:charge|charged|declined|failed|failing|fail|go through|gone through|"
                             r"went through|deducted|debited|twice|duplicate|refund)\b",text,re.I)
        return bool(broad and not specific)

    def retrieve(self,text,previous,hit):
        ref = (previous.get("source") or {}).get("ref") or self.legacy_actions.get(previous.get("action"))
        if ref in self.questions and self.questions[ref]:
            origin = "TroubleshootingStep:"+ref.lower()
            edges = [e for e in self.kb.retrieve_graph_context([origin],1)
                     if e["a"]==origin and e["rel"]=="ANSWER_LEADS_TO"]
            allowed = {e["b"].split(":",1)[1] for e in edges}
            options = {k:v for k,v in self.questions[ref].items() if k.lower() in allowed}
            chunk = self.kb.by_ref[ref]
            conditions = chunk["metadata"].get("conditions",{}).get(chunk["section"])
            exact = any(normalized(text)==normalized(example) for examples in options.values() for example in examples)
            # Do not let a broad "wrong invoice" or "payment issue" phrase
            # pick a specific branch by embedding alone; ask the focused question.
            vague = ((chunk["section"] == "ask_payment_need" and self.vague_payment(text))
                     or (chunk["section"] != "ask_billing" and self.vague_mismatch(text)))
            target = None if vague and not exact else self.match(text,options,.54,conditions)
            if target:
                return self.kb.by_ref[target], [e for e in edges if e["b"].endswith(":"+target.lower())]
            if chunk["section"] == "ask_payment_need" and self.vague_payment(text):
                return chunk, []
        # A direct copy/download request is an FAQ action, not an invitation
        # to ask whether the invoice itself is wrong.
        if re.search(r"\b(?:download|copy|pdf|receipt)\b",text,re.I):
            return None,[]
        # A topic word can supersede an exhausted FAQ answer ("I downloaded the
        # invoice" → "this is the wrong invoice"), but a bare "yes" must not
        # jump into an unrelated entry question.
        if ref and not self.topic_cue(text):
            return None,[]
        target = self.match(text,self.entries,.74)
        if target:
            return self.kb.by_ref[target], []
        return None,[]
