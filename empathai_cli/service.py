import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from contextlib import contextmanager

from .report import console, elapsed


def retrieval(report, kb, bundle, start):
    report.event("GRAPH_RAG","Embedding / FAISS vector search and Kùzu traversal completed",
                 latency_ms=elapsed(start),encoder=kb.model,entities=bundle["entities"],edges=bundle["edges"])
    for rank,ref in enumerate(bundle["refs"],1):
        chunk = kb.by_ref[ref]
        report.event("GRAPH_RAG","Ranked evidence",rank=rank,ref=ref,document_id=chunk["document_id"],
                     passage=chunk["passage"],hybrid_score=bundle["scores"][ref])


def graph_test(report):
    from empath.graphrag.engine import GraphKnowledge
    from empath.care import recognize_intent
    class MeasuredKnowledge(GraphKnowledge):
        def retrieve_vector_context(self,query,k=5):
            start = perf_counter()
            hits = super().retrieve_vector_context(query,k)
            report.event("GRAPH_RAG","Query encoded and FAISS searched", cosine_hits=hits,
                         encoder=self.model,duration_ms=elapsed(start))
            return hits

        def retrieve_graph_context(self,entities,depth=2):
            start = perf_counter()
            edges = super().retrieve_graph_context(entities,depth)
            report.event("GRAPH_RAG","Knowledge graph searched",seed_nodes=entities,depth=depth,
                         cited_edge_count=len(edges),duration_ms=elapsed(start))
            return edges

    with console.status("Loading embedding model and knowledge stores…"):
        kb = MeasuredKnowledge(os.getenv("EMPATH_KB","knowledge"))
    context = []
    turns = 0
    while True:
        query = input("Retrieval query (/end to return): ").strip()
        if not query or query=="/end":
            return "pass" if turns else "skipped"
        report.event("SESSION","Query and context loaded",private=query,context=context)
        report.event("INTENT","Intent identified",intent=recognize_intent(query))
        start = perf_counter()
        bundle = kb.hybrid_retrieve(query,context)
        retrieval(report,kb,bundle,start)
        report.event("INTENT","Issue route",issue=kb.route(query,bundle))
        context = bundle["entities"] if input("Carry entities into next query? [y/N] ").strip().lower()=="y" else []
        turns += 1


@contextmanager
def session(report):
    from empath.care import Care
    from empath.cases import CaseStore

    class MonitoredCare(Care):
        def retrieve(self, state):
            start = perf_counter()
            result = super().retrieve(state)
            report.event("INTENT","Intent and issue", intent=result.get("intent",state["intent"]),issue=result["hit"])
            retrieval(report,self.kb,result["retrieval"],start)
            return result

        def generate(self,state):
            start = perf_counter()
            result = super().generate(state)
            report.event("GENERATION","Response produced",engine=result["model_used"],duration_ms=elapsed(start))
            return result

        def verify(self,state):
            result = super().verify(state)
            report.event("VERIFY","Evidence checks completed" if state.get("dialogue_source") or state["action"] in ("answer","graph_answer","explain")
                         else "Dialogue policy; no knowledge answer to verify", action=state["action"])
            return result

    with console.status("Loading customer-care workflow…"):
        care = MonitoredCare(os.getenv("EMPATH_KB","knowledge"), demo=False)
    with TemporaryDirectory() as tmp:
        case = CaseStore(Path(tmp)/"cli.sqlite").create("terminal-test")
        yield care,case


def turn(care,case,text,report):
    start = perf_counter()
    report.event("SESSION","Conversation context loaded",prior_messages=len(case["messages"]),private=text)
    case = care.respond(case,text,defer_insights=True)
    reply = case["messages"][-1]
    report.event("CARE","Assistant reply",private=reply["text"],status=case["status"],action=reply["action"],
                 issue=case["issue"],duration_ms=elapsed(start))
    return case


def text_test(report):
    with session(report) as (care,case):
        while case["status"]=="open":
            text = input("Customer (/end to exit): ").strip()
            if text=="/end":
                break
            if text:
                case = turn(care,case,text,report)
    return "pass" if case["messages"] else "skipped"
