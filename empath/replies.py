"""Generate a reply within a finite grammar of source-grounded continuations."""
import json
import os
from urllib.request import Request, urlopen

import torch


@torch.inference_mode()
def draft_grounded(llm, history, sources, edges):
    """Open decoding; the caller must validate the draft before showing it."""
    tokenizer,model = llm
    refs = {s["ref"] for s in sources}
    paths = [f"{e['a']} {e['rel']} {e['b']}" for e in edges if e["ref"] in refs]
    context = "\n".join(f"{m['role']}: {m['text'][:180]}" for m in history[-3:])
    evidence = "\n".join(s["passage"] for s in sources)
    prompt = (f"Use the support guide to answer the customer in ordinary English. "
              f"Keep its conditions and follow-up question. Do not add facts.\n"
              f"Support guide: {evidence}\nConversation: {context}\n"
              f"Related facts: {'; '.join(paths[:3])}\nReply:")
    inputs = tokenizer(prompt,return_tensors="pt",truncation=True,max_length=512)
    output = model.generate(**inputs,max_new_tokens=128,do_sample=False)
    return tokenizer.decode(output[0],skip_special_tokens=True).strip()


@torch.inference_mode()
def local_reply(llm, prompt, alternatives):
    tokenizer, model = llm
    inputs = tokenizer(prompt, truncation=True, max_length=512, return_tensors="pt")
    sequences = [tokenizer.encode(text, add_special_tokens=True) for text in alternatives]
    def allowed(batch_id, generated):
        prefix = generated.tolist()[1:]  # T5 decoder start token
        return list({seq[len(prefix)] for seq in sequences
                     if len(seq) > len(prefix) and seq[:len(prefix)] == prefix})
    tokens = model.generate(**inputs, max_new_tokens=max(map(len, sequences)),
                            prefix_allowed_tokens_fn=allowed, do_sample=False, num_beams=1)
    # Return the exact original string (tokenization may normalize punctuation).
    return alternatives[sequences.index(tokens[0, 1:].tolist())]


def api_reply(prompt, alternatives):
    """Optional OpenAI-compatible chat API. Only allow exact approved outputs."""
    key = os.getenv("EMPATH_API_KEY")
    url = os.getenv("EMPATH_API_URL")
    if not key or not url:
        raise ValueError("API is not configured.")
    payload = {"model": os.environ.get("EMPATH_API_MODEL", "gpt-4o-mini"), "temperature": 0,
               "messages": [{"role":"system","content":"Return one of the supported replies exactly, without its letter."},
                            {"role":"user","content":prompt}]}
    request = Request(url, data=json.dumps(payload).encode(), headers={
        "Content-Type":"application/json", "Authorization":"Bearer "+key})
    with urlopen(request, timeout=15) as response:
        text = json.load(response)["choices"][0]["message"]["content"].strip()
    if text not in alternatives:
        raise ValueError("Ungrounded API reply.")
    return text
