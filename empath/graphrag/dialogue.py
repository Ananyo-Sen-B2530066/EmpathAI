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

    @staticmethod
    def answer_variants(text):
        """Allow short corrections such as "I said payment" to match a branch."""
        words = normalized(text)
        stripped = re.sub(
            r"^(?:i (?:said|mean|meant)|(?:it s|it is|this is) about|about|the issue is)\s+",
            "", words)
        return {words, stripped}

    @torch.inference_mode()
    def match(self, text, mapping, threshold, conditions=None):
        if not mapping:
            return None
        variants = self.answer_variants(text)
        for ref,examples in mapping.items():
            if any(normalized(example) in variants for example in examples):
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
    def asks_question(text):
        """An explicit question can switch topics; a short statement or
        misrecognition should keep the assistant on the pending question."""
        text = text.strip()
        if text.endswith("?"):
            return True
        return re.match(
            r"^(?:what|when|where|who|why|how|which|can|could|do|does|did|is|are|"
            r"will|would|should|please (?:tell|show|explain))\b", text, re.I) is not None

    @staticmethod
    def vague_payment(text):
        """A restated payment problem, not yet a charge or failed-payment choice."""
        words = normalized(text)
        broad = bool(re.search(r"\bpayment\s+(?:issue|problem)\b",text,re.I)
                     or words in ("payment", "a payment", "payment issue", "payment problem"))
        specific = re.search(r"\b(?:charge|charged|declined|failed|failing|fail|go through|gone through|"
                             r"went through|deducted|debited|twice|duplicate|refund)\b",text,re.I)
        return bool(broad and not specific)

    @staticmethod
    def payment_charge_answer(text):
        """Resolve yes/no and bank-charge paraphrases at the charge question.

        A general NLI check scores these short replies below its threshold, and
        embedding similarity can rank a positive and negative answer close
        together. Check negation first, then affirmative evidence.
        """
        if text.strip().endswith("?"):
            return None
        t = " ".join(text.casefold().replace("’", "'").split())
        plain = " ".join(re.sub(r"[^a-z0-9' ]+", " ", t).split())
        if re.search(r"\b(?:not sure|unsure|maybe|i think so|i guess|don't know|do not know|"
                     r"can't tell|cannot tell|hard to tell)\b", t):
            return None
        negative = (
            re.fullmatch(r"(?:no|nope|nah|not really|not at all)", plain)
            or re.search(r"\b(?:no|without|never)\s+(?:a |any |the )?(?:charge|charges|debit|payment|transaction|money)\b", t)
            or re.search(r"\b(?:nothing|none)\b[^.!?]*\b(?:charge\w*|debit\w*|deduct\w*|taken|left|came out|come out|statement|account)\b", t)
            or re.search(r"\b(?:don't|do not|doesn't|does not|didn't|did not|can't|cannot|can not|"
                         r"haven't|have not|hasn't|has not|isn't|is not|wasn't|was not)\b[^.!?]*\b"
                         r"(?:see|show\w*|appear\w*|display\w*)\b[^.!?]*\b"
                         r"(?:charge\w*|debit\w*|deduct\w*|pending|posted|payment|transaction|it|that|this)\b", t)
            or re.search(r"\b(?:charge\w*|debit\w*|deduct\w*)\b[^.!?]*\b"
                         r"(?:not|isn't|is not|wasn't|was not|hasn't|has not|didn't|did not)\b[^.!?]*\b"
                         r"(?:show\w*|appear\w*|post\w*|clear\w*|there)\b", t)
            or re.search(r"\b(?:don't|do not|doesn't|does not|didn't|did not|can't|cannot|can not|"
                         r"haven't|have not|hasn't|has not|isn't|is not|wasn't|was not)\b[^.!?]*\b"
                         r"(?:charge\w*|debit\w*|deduct\w*|taken|left|changed|pending|posted)\b", t)
            or re.search(r"\bnot\s+(?:yet\s+)?(?:charged|debited|deducted|posted|pending)\b", t)
            or re.search(r"\b(?:balance|statement)\b[^.!?]*\b(?:not|hasn't|has not|didn't|did not)\s+"
                         r"(?:changed|updated|moved)\b", t)
        )
        if negative:
            return "billing-intake#4"
        positive = (
            re.fullmatch(r"(?:yes|yeah|yep|yup|correct|right|i can|i do|i did|that's right|"
                         r"yes i can|yes i do|i can see that|i see that|yes i can see that|"
                         r"i see it|i can see it)", plain)
            or re.search(r"\b(?:see|sees|saw|notice\w*|show\w*)\b[^.!?]*\b"
                         r"(?:charge\w*|debit\w*|deduct\w*|pending|posted|it|that|this)\b", t)
            or re.search(r"\b(?:bank|card|account|statement|balance)\b[^.!?]*\b"
                         r"(?:charged|charge\w*|debited|deducted|pending|posted|taken|left|went out|gone through|shows?)\b", t)
            or re.search(r"\b(?:there is|there's|money)\b[^.!?]*\b(?:charge\w*|debit\w*|deduct\w*|pending|posted|left|taken|out)\b", t)
            or re.search(r"\bcharge\w*\s+(?:on|in|to)\s+(?:my|the)\s+(?:card|account|statement|bill)\b", t)
            or re.search(r"\b(?:charged|debited|deducted|pending|posted)\b", t)
        )
        if positive:
            return "billing-intake#3"
        return None

    @staticmethod
    def duplicate_charge_issue(text):
        """Detect a duplicate-charge description without catching failed attempts."""
        t = " ".join(text.casefold().replace("’", "'").split())
        return re.search(
            r"\b(?:duplicate\s*(?:charge\w*|payment\w*|bill\w*)|double[-\s]?charg\w*|"
            r"(?:charged|billed|charge\w*|bill\w*)\b[^.!?]{0,30}\b(?:twice|two times|double)\b|"
            r"two\s+(?:charge\w*|payments|bills|line items))\b", t) is not None

    @staticmethod
    def payment_order_answer(text):
        """Resolve paid/unpaid paraphrases at the order-status question."""
        if text.strip().endswith("?"):
            return None
        t = " ".join(text.casefold().replace("’", "'").split())
        if re.search(r"\b(?:not sure|unsure|maybe|i think so|i guess|don't know|do not know|"
                     r"can't tell|cannot tell|hard to tell|pending)\b", t):
            return None
        if (re.search(r"\bunpaid\b", t)
                or re.search(r"\b(?:not|never)\s+(?:yet\s+|been\s+)?paid\b", t)
                or re.search(r"\b(?:hasn't|has not|haven't|have not|isn't|is not|wasn't|was not|"
                             r"didn't|did not)\s+(?:been\s+)?pa(?:id|y)\b", t)):
            return "investigation#1"
        if re.search(r"\bpaid\b", t):
            return "billing-intake#5"
        return None

    @staticmethod
    def payment_go_through_issue(text):
        """Recognize a failed-payment description, including garbled forms.

        At billing entry or the focused payment question, a reply that mentions
        a payment going through is choosing the failed-payment branch unless it
        clearly says the payment already went through successfully.
        """
        t = " ".join(text.casefold().replace("’", "'").split())
        payment = r"\b(?:payment|transaction|card|checkout)\b"
        go_through = r"\b(?:go|going|goes|went|gone)\s+through\b"
        negative_aux = r"\b(?:didn't|did not|doesn't|does not|won't|will not|can't|cannot|hasn't|has not|haven't|have not|never|not)\b"
        if re.search(payment + r".{0,60}" + go_through, t):
            if not re.search(r"\b(?:went|gone)\s+through\b", t) or re.search(negative_aux, t):
                return True
        return re.search(payment + r".{0,60}\b(?:didn't|did not|doesn't|does not|won't|will not|can't|cannot|"
                                      r"hasn't|has not|haven't|have not|not|failed|declined|failing|rejected|"
                                      r"unsuccessful|refused)\b", t) is not None

    def retrieve(self,text,previous,hit):
        ref = (previous.get("source") or {}).get("ref") or self.legacy_actions.get(previous.get("action"))
        if ref in self.questions and self.questions[ref]:
            origin = "TroubleshootingStep:"+ref.lower()
            edges = [e for e in self.kb.retrieve_graph_context([origin],1)
                     if e["a"]==origin and e["rel"]=="ANSWER_LEADS_TO"]
            allowed = {e["b"].split(":",1)[1] for e in edges}
            options = {k:v for k,v in self.questions[ref].items() if k.lower() in allowed}
            chunk = self.kb.by_ref[ref]
            if (self.duplicate_charge_issue(text) and hit == "duplicate"
                    and chunk["section"] in ("ask_billing", "ask_payment_need",
                                             "ask_payment_charge", "ask_payment_order")):
                return None, []
            conditions = chunk["metadata"].get("conditions",{}).get(chunk["section"])
            exact = any(normalized(text)==normalized(example) for examples in options.values() for example in examples)
            # Do not let a broad "wrong invoice" or "payment issue" phrase
            # pick a specific branch by embedding alone; ask the focused question.
            vague = ((chunk["section"] == "ask_payment_need" and self.vague_payment(text))
                     or (chunk["section"] != "ask_billing" and self.vague_mismatch(text)))
            target = None
            if chunk["section"] in ("ask_billing", "ask_payment_need"):
                if (chunk["section"] == "ask_payment_need" and self.duplicate_charge_issue(text)
                        and "service.json#duplicate/1" in options):
                    target = "service.json#duplicate/1"
                elif self.payment_go_through_issue(text) and "billing-intake#2" in options:
                    target = "billing-intake#2"
            if target is None and chunk["section"] == "ask_payment_charge":
                target = self.payment_charge_answer(text)
                if target not in options:
                    target = None
            elif target is None and chunk["section"] == "ask_payment_order":
                target = self.payment_order_answer(text)
                if target not in options:
                    target = None
            elif target is None and chunk["section"] == "ask_payment_need" and re.search(
                    r"\b(?:charge\w*|debit\w*|deduct\w*|pending|posted|bank|card|account|statement|money)\b",
                    text, re.I):
                answer = self.payment_charge_answer(text)
                if answer == "billing-intake#3" and "billing-intake#3" in options:
                    target = answer
                elif answer == "billing-intake#4" and "billing-intake#2" in options:
                    target = "billing-intake#2"
            if (target is None and chunk["section"] == "ask_checkout_error" and not self.asks_question(text)
                    and hit not in self.kb.articles and "billing-intake#6" in options):
                target = "billing-intake#6"
            if target is None:
                target = None if vague and not exact else self.match(text,options,.54,conditions)
            if target:
                return self.kb.by_ref[target], [e for e in edges if e["b"].endswith(":"+target.lower())]
            if chunk["section"] == "ask_payment_need" and self.vague_payment(text):
                return chunk, []
            # Stay with the pending question when the reply is an unclear
            # statement rather than a new question or a different FAQ topic.
            if not self.asks_question(text) and hit not in self.kb.articles:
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
