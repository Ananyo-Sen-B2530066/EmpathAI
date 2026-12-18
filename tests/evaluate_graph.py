"""Run from the project root: python -m tests.evaluate_graph."""
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from empath.care import Care
from empath.cases import CaseStore
from empath.graphrag.graph import extract_graph


def scores(kb, rows, mode, depth):
    results = []
    for query, gold in rows:
        result = kb.hybrid_retrieve(query, mode=mode, k=3, depth=depth)
        hits = [i for i, ref in enumerate(result["refs"], 1) if ref in gold]
        edges = result["edges"]
        results.append(dict(query=query, refs=result["refs"], precision=len(hits)/3,
                            recall=len(hits)/len(gold), rr=1/min(hits) if hits else 0,
                            relevant_edges=sum(e["ref"] in gold for e in edges), edges=len(edges)))
    edge_count = sum(r["edges"] for r in results)
    return dict(p_at_3=mean(r["precision"] for r in results),
                recall_at_3=mean(r["recall"] for r in results), mrr=mean(r["rr"] for r in results),
                traversal_relevance=sum(r["relevant_edges"] for r in results)/edge_count if edge_count else None,
                queries=results)


def extraction(kb):
    # Independently labelled assertions from the authored policy/procedure files.
    records = [c for c in kb.records if c["metadata"]["category"] in ("policy","troubleshooting")]
    lexicon = json.loads(Path("knowledge/approved/catalog.json").read_text())["entities"]
    nodes, edges = extract_graph(records, lexicon)
    actual = {(e["a"], e["rel"], e["b"], e["ref"]) for e in edges if e["rel"] != "DOCUMENT_DESCRIBES_ENTITY"}
    issue = "CustomerIssue:payment discrepancy"
    invoice = "CustomerIssue:incorrect invoice"
    delivery = "CustomerIssue:delivery tracking issue"
    signin = "CustomerIssue:sign-in recovery issue"
    duplicate = "CustomerIssue:duplicate charge issue"
    returns = "CustomerIssue:return or refund request"
    wrong_order = "CustomerIssue:wrong order issue"
    support = "EscalationCondition:support review"
    gold = {
        (issue,"ISSUE_CONCERNS_PAYMENT","Payment:payment","investigation#1"),
        (issue,"ISSUE_CONCERNS_ORDER","Order:order","investigation#1"),
        (issue,"ISSUE_RELATES_TO_POLICY","Policy:payment review policy","payment-policy#1"),
        (issue,"ISSUE_RELATES_TO_POLICY","Policy:order status policy","order-policy#1"),
        (issue,"ISSUE_REQUIRES_TROUBLESHOOTING","TroubleshootingStep:payment investigation procedure","investigation#1"),
        (issue,"ISSUE_REQUIRES_ESCALATION","EscalationCondition:billing review","investigation#2"),
        ("Policy:payment review policy","POLICY_GOVERNS_ACTION","Refund:refund decisions","payment-policy#1"),
        (invoice,"ISSUE_CONCERNS_ORDER","Order:order","invoice-review#1"),
        (invoice,"ISSUE_RELATES_TO_POLICY","Policy:invoice review policy","invoice-review#1"),
        (invoice,"ISSUE_REQUIRES_ESCALATION","EscalationCondition:billing review","invoice-review#1"),
        ("Policy:invoice review policy","POLICY_GOVERNS_ACTION","Refund:refund decisions","invoice-review#1"),
        (delivery,"ISSUE_REQUIRES_ESCALATION",support,"service-policies#1"),
        (delivery,"ISSUE_REQUIRES_TROUBLESHOOTING","TroubleshootingStep:delivery tracking procedure","service-policies#1"),
        (signin,"ISSUE_REQUIRES_ESCALATION",support,"service-policies#2"),
        (signin,"ISSUE_REQUIRES_TROUBLESHOOTING","TroubleshootingStep:account recovery procedure","service-policies#2"),
        (duplicate,"ISSUE_REQUIRES_ESCALATION","EscalationCondition:billing review","service-policies#3"),
        (duplicate,"ISSUE_RELATES_TO_POLICY","Policy:payment review policy","service-policies#3"),
        (returns,"ISSUE_REQUIRES_ESCALATION",support,"service-policies#4"),
        (returns,"ISSUE_RELATES_TO_POLICY","Policy:return review policy","service-policies#4"),
        ("Policy:return review policy","POLICY_GOVERNS_ACTION","Refund:refund decisions","service-policies#4"),
        (wrong_order,"ISSUE_REQUIRES_ESCALATION",support,"service-policies#5"),
    }
    def prf(found, expected):
        p = len(found & expected)/len(found) if found else 0
        r = len(found & expected)/len(expected)
        return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0, gold=len(expected))
    expected_nodes = {x for a, _, b, _ in gold for x in (a,b)} | {"SupportDepartment:billing"}
    return dict(entities=prf({k for k,v in nodes.items() if v["kind"]!="Document"},expected_nodes),
                relations=prf(actual,gold))


def dialogue(care):
    with TemporaryDirectory() as tmp:
        store = CaseStore(Path(tmp)/"eval.sqlite")
        def run(case, query):
            return care.respond(case, query, defer_insights=True)
        case = run(store.create("eval"), "My payment was deducted, but my order still shows unpaid.")
        first = case["messages"][-1]
        case = run(case,"The debit is posted.")
        unknown = [run(store.create("eval"), q)["messages"][-1]["action"] for q in
                   ["Does the shop repair telescopes?", "Which cryptocurrency will rise tomorrow?"]]
        return dict(approved_passages_verbatim=all(care.kb.valid(s) and s["passage"] in first["text"] for s in first["evidence"]),
                    payment_answer_correct=first["action"]=="graph_answer" and
                    {"order-policy#1","payment-policy#1","investigation#1"}=={s["ref"] for s in first["evidence"]},
                    context_retained=case["issue"]=="payment-discrepancy",
                    warranted_escalation=case["status"]=="waiting" and first["action"]!="ticket",
                    unsupported_answer_rate=sum(a!="unknown" for a in unknown)/len(unknown))


if __name__ == "__main__":
    care = Care(demo=True)
    questions = json.loads(Path("tests/graph_questions.json").read_text())
    validation = {d: scores(care.kb, questions["validation"], "hybrid", d)["mrr"] for d in (1,2)}
    depth = max(validation, key=lambda d: (validation[d], d))
    report = dict(validation_mrr=validation, depth=depth, extraction=extraction(care.kb), dialogue=dialogue(care),
                  held_out={mode:scores(care.kb,questions["test"],mode,depth) for mode in ("vector","graph","hybrid")})
    Path("docs/graph-evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
    for mode, row in report["held_out"].items():
        print(mode, {k:v for k,v in row.items() if k!="queries"})
    print(report["dialogue"], report["extraction"])
