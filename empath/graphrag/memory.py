"""Case-local records and read-only adapters; none of these fields are indexed."""
import re
from empath.recognition import FACE, SPEECH, LABELS


def emotion_signals(rows):
    result=[]
    for turn,row in enumerate(rows,1):
        for modality,model in (("face",FACE),("speech",SPEECH)):
            values=row["features"].get(modality)
            if values is not None:
                i=max(range(len(values)),key=values.__getitem__)
                result.append(dict(turn=turn,modality=modality,model=model,emotion=LABELS[i],
                                   confidence=values[i],timestamp=row.get("start")))
    return result


def manage_conversation(case,state):
    memory=case.setdefault("knowledge_memory",dict(entities=[],questions=[],outcomes=[],refs=[]))
    bundle=state.get("retrieval",{})
    memory["entities"]=list(dict.fromkeys([*memory["entities"],*bundle.get("entities",[])]))
    prior=case["messages"][-2] if len(case["messages"])>=2 else {}
    if prior.get("source") and state["intent"] in ("unresolved","resolved","next","payment_investigation"):
        memory["outcomes"].append(dict(step=prior["source"]["ref"],reported=state["intent"],turn=len(case["messages"])))
    for q in re.findall(r"[^.!?\n]+\?",state["reply"]):
        if q.strip() not in memory["questions"]:
            memory["questions"].append(q.strip())
    memory["refs"]=list(dict.fromkeys([*memory["refs"],*[s["ref"] for s in state.get("evidence",[])],
                                       *([state["source"]["ref"]] if state.get("source") else [])]))
    memory.update(issue=case["issue"],intent=state["intent"],status=case["status"])
    return memory


def prepare_handoff(case,reason):
    messages=case["messages"]
    stated=[m["text"] for m in messages if m["role"]=="customer"]
    memory=case.get("knowledge_memory",{})
    sources={s["ref"]:s for m in messages for s in m.get("evidence",[])}
    return dict(id="DEMO-"+case["id"][:12],reason=reason,issue=case["issue"] or "Needs clarification",
                reference=case.get("reference"),
                summary=f"{case['issue'] or 'Unclassified request'}; {len(case['steps'])} guidance step(s) supplied; human review requested.",
                stated_problem=stated[0] if stated else "",intent=memory.get("intent"),
                entities=memory.get("entities",[]),step_outcomes=memory.get("outcomes",[]),
                source_references=memory.get("refs",[]),policies=[s for s in sources.values() if s.get("metadata",{}).get("category")=="policy"],
                customer_statements=stated[-6:],guidance_given=[m["source"] for m in messages if m.get("source")],
                unresolved_signals=case["failures"],possible_context=case["events"][-2:],
                optional_model_cues=emotion_signals(case["rows"])[-4:],
                emotion_state=case.get("emotion_state") or {},
                emotion_trend=case.get("emotion_history", [])[-4:],
                recommended_next_step="Billing should reconcile the debit with the order before deciding any adjustment."
                if case["issue"]=="payment-discrepancy" else "Review the quoted request and prior steps with the customer.")
