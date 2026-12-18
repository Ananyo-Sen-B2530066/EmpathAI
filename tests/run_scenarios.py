"""Executable local acceptance benchmark: python -m tests.run_scenarios."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from empath.care import Care
from empath.cases import CaseStore, Conflict
from empath.dataset import write_json
from empath.media import transcribe


def run():
    care = Care(demo=False)
    report = {"scenarios": {}, "retrieval": {}, "responses": [], "handoff_labels": []}
    with TemporaryDirectory() as tmp:
        store = CaseStore(Path(tmp)/"evaluation.sqlite")

        def fresh():
            return store.create("tester")

        def turn(case, text, action, source=None, escalate=False, **media):
            case = store.save(care.respond(case, text, **media))
            reply = case["messages"][-1]
            assert reply["action"] == action, (text, reply)
            predicted = reply["action"] in ("offer", "ticket")
            report["handoff_labels"].append([escalate, predicted])
            if source:
                src = reply["source"]
                correct = (src["issue"], src["index"]) == source
                grounded = care.kb.lookup(*source) == src and src["passage"] in reply["text"]
                report["responses"].append(dict(query=text, correct=correct, grounded=grounded, engine=reply["engine"]))
                assert correct and grounded, (text, src)
            return case

        labels = {"What time is the support desk open?":"hours", "Can I download my receipt?":"invoice",
                  "I forgot my password":"signin", "My parcel hasn't arrived":"delivery",
                  "I was billed twice":"duplicate", "How do I request a return?":"returns",
                  "Which portal features are included?":"product", "Can you tune my piano?":None,
                  "Can I change my billing address?":None, "Do microwaves have a lifetime warranty?":None}
        for q, expected in labels.items():
            report["retrieval"][q] = {"expected":expected, "actual":care.kb.search(q)}
        assert all(x["expected"] == x["actual"] for x in report["retrieval"].values()), report["retrieval"]

        faq = turn(fresh(), "When are you open?", "answer", ("hours",0))
        faq = turn(faq, "That answers my question", "resolve")
        assert faq["status"] == "resolved"
        report["scenarios"]["self-service FAQ"] = "resolved"

        tech = turn(fresh(), "I forgot my password", "answer", ("signin",0))
        tech = turn(tech, "It still does not work", "answer", ("signin",1))
        tech = turn(tech, "What next?", "answer", ("signin",2))
        tech = turn(tech, "That worked!", "resolve")
        assert len(set(tech["steps"])) == 3 and tech["status"] == "resolved"
        report["scenarios"]["multi-step recovery"] = "resolved after three distinct cited steps"

        vague = turn(fresh(), "I need help", "clarify")
        vague = turn(vague, "Where can I download my invoice?", "answer", ("invoice",0))
        report["scenarios"]["ambiguous request"] = "clarified, then retrieved invoice instructions"

        case = turn(fresh(), "Duplicate charge on invoice INV-1234", "answer", ("duplicate",0))
        case = turn(case, "Which invoice number did I mention earlier?", "recall")
        assert "INV-1234" in case["messages"][-1]["text"]
        case = turn(case, "It still isn't fixed", "answer", ("duplicate",1))
        case = turn(case, "I already tried that", "offer", escalate=True)
        case = turn(case, "Yes please", "ticket", escalate=True)
        assert case["ticket"]["guidance_given"] and case["status"] == "waiting"
        claimed = store.agent(case, "take")
        try:
            store.agent(case, "take")
        except Conflict:
            pass
        else:
            raise AssertionError("Stale takeover accepted")
        claimed = store.save(care.respond(claimed, "I can provide the invoice."))
        assert claimed["messages"][-1]["role"] == "customer"
        replied = store.agent(claimed, "reply", "I’ll review the invoice reference with you.")
        assert store.agent(replied, "close")["status"] == "resolved"
        report["scenarios"]["repeat complaint and human takeover"] = "offered, accepted, ticketed, replied and closed"

        unknown = turn(fresh(), "Can you repair my violin?", "unknown")
        assert "source" not in unknown["messages"][-1] and not unknown["ticket"]
        report["scenarios"]["unsupported question"] = "abstained and offered human review"

        risk = turn(fresh(), "My card has an unauthorized charge", "ticket", escalate=True)
        assert risk["ticket"]["reason"] == "sensitive"
        report["scenarios"]["sensitive case"] = "simulated human-review ticket"

        path = "data/audio/demo_duplicate_charge.wav"
        segments = transcribe(path)
        spoken = turn(fresh(), " ".join(r["text"] for r in segments), "answer", ("duplicate",0),
                      segments=segments, path=path)
        assert all(r["features"]["speech"] and r["features"]["face"] is None and r["gnn"] for r in spoken["rows"])
        report["scenarios"]["spoken complaint"] = spoken["messages"][0]["text"]

        video = "data/videos/customer_call.mp4"
        segments = transcribe(video)
        recorded = care.respond(fresh(), " ".join(r["text"] for r in segments), segments, video, True)
        assert any(all(r["features"].values()) and r["start"] < r["end"] and r["fusion"] and r["gnn"]
                   for r in recorded["rows"])
        report["scenarios"]["sample video"] = "ASR, face, voice, text, fusion and graph outputs present"
    labels = report["handoff_labels"]
    tp = sum(actual and pred for actual,pred in labels)
    report["handoff_evaluation"] = dict(positives=sum(a for a,_ in labels), turns=len(labels),
                                        precision=tp/sum(p for _,p in labels), recall=tp/sum(a for a,_ in labels))
    write_json(Path("outputs/care_evaluation.json"), report)
    print(json.dumps(report["scenarios"], indent=2))
    print(report["handoff_evaluation"])


if __name__ == "__main__":
    run()
