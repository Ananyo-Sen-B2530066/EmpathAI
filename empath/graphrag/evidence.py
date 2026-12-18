import re
import torch


def evidence_options(sources):
    body="\n\n".join(s["passage"] for s in sources)
    return [body, "Here’s what the support guide says:\n\n"+body]


def verify_response(kb,reply,sources,allowed):
    if not sources or not all(kb.valid(s) for s in sources):
        return False
    return reply in allowed and all(s["passage"] in reply for s in sources)


@torch.inference_mode()
def supported_draft(reply,sources,nli):
    """Require coverage in both directions, including the actual clarifying question."""
    if not reply:
        return False
    text = " ".join(s["passage"] for s in sources)
    split = lambda value: re.split(r"(?<=[.!?])\s+",value.strip())
    guide, draft = split(text),split(reply)
    if not all(line.endswith((".","?","!")) for line in draft):
        return False
    # An entailment classifier is not a reliable verifier for interrogatives,
    # negation or numbers. Preserve questions, qualifications and quantities.
    protected = lambda line: line.endswith("?") or re.search(
        r"\d|\b(?:if|when|unless|until|not|no|only|must|cannot|never|before)\b",line,re.I)
    if any(line not in draft for line in guide if protected(line)):
        return False
    if any(line not in guide for line in draft if protected(line)):
        return False
    pairs = [(text,line) for line in draft if line not in guide]
    pairs += [(reply,line) for line in guide if line not in draft]
    if not pairs:
        return True
    tokenizer,model = nli()
    inputs = tokenizer([a for a,_ in pairs],[b for _,b in pairs],return_tensors="pt",padding=True,truncation=True)
    probs = model(**inputs).logits.softmax(-1)[:,model.config.label2id["entailment"]]
    return bool((probs>=.95).all())


def contextual_entities(case,text):
    if case["issue"]=="payment-discrepancy" and re.search(
            r"\b(posted|pending|unverified|cannot verify|can't tell|not sure|unclear|still unpaid|went through|already checked)\b",text,re.I):
        return ["CustomerIssue:payment discrepancy","Payment:payment","Order:order"]
    return []
