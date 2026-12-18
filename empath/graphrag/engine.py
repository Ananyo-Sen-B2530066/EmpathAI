"""Atomic, content-addressed index snapshots. Queries and case state are never indexed."""
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from empath.knowledge import Knowledge
from .documents import ingest_documents, process_documents
from .graph import build_knowledge_graph, entity_mentions, norm, traverse
from .vectors import DEFAULT_MODEL, encoder, generate_embeddings, worker


def update_knowledge_graph(directory="knowledge", storage="outputs/graph-rag", model=DEFAULT_MODEL,
                           target_words=140, overlap=0):
    chunks=process_documents(ingest_documents(directory),target_words,overlap)
    if not chunks:
        raise ValueError("No approved knowledge chunks")
    catalog=Path(directory)/"approved/catalog.json"
    lexicon=json.loads(catalog.read_text()).get("entities",{}) if catalog.exists() else {}
    settings=[chunks,lexicon,model,encoder(model)[1], "schema-1"]
    fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    root=Path(storage)
    root.mkdir(parents=True,exist_ok=True)
    dest=root/fingerprint
    with FileLock(str(root/"build.lock")):
        if not dest.exists():
            with TemporaryDirectory(dir=root) as tmp:
                staging=Path(tmp)/"snapshot"
                staging.mkdir()
                texts=["\n".join([c["title"],c["section"],*c["queries"],c["passage"]]) for c in chunks]
                vec=generate_embeddings(texts,model,root/"embeddings.sqlite")
                matrix=Path(tmp)/"matrix.npy"
                np.save(matrix,vec)
                worker("build",staging/"support.faiss",matrix)
                nodes=build_knowledge_graph(staging/"support.kuzu",chunks,lexicon)
                (staging/"metadata.json").write_text(json.dumps(dict(chunks=chunks,nodes=nodes,model=model,
                                                                      revision=settings[3]),ensure_ascii=False))
                staging.rename(dest)
    return dest


class GraphKnowledge(Knowledge):
    def __init__(self, directory="knowledge", storage=None, model=None, target_words=140, overlap=0):
        super().__init__(directory)
        self.model=model or os.getenv("EMPATH_EMBEDDER",DEFAULT_MODEL)
        self.path=update_knowledge_graph(directory,storage or os.getenv("EMPATH_INDEX","outputs/graph-rag"),
                                         self.model,target_words,overlap)
        data=json.loads((self.path/"metadata.json").read_text())
        self.records=data["chunks"]
        self.by_ref={c["ref"]:c for c in self.records}
        self.lexicon={n["name"]:[n["kind"],*n["aliases"]] for n in data["nodes"].values()
                      if n["kind"] not in ("Document","TroubleshootingStep") or n["aliases"]}
        # Include explicitly named steps as possible seeds, not opaque FAQ step IDs.
        for n in data["nodes"].values():
            if n["kind"]=="TroubleshootingStep" and n["name"] not in self.by_ref:
                self.lexicon[n["name"]]=[n["kind"],*n["aliases"]]

    def retrieve_vector_context(self,query,k=5):
        net,_=encoder(self.model)
        q=net.encode(query,normalize_embeddings=True,show_progress_bar=False)
        return [(self.records[i]["ref"],v) for i,v in worker("search",self.path/"support.faiss",k,query=q.tolist())]

    def retrieve_graph_context(self,entities,depth=2):
        edges=traverse(self.path/"support.kuzu",entities,depth)
        unique={}
        for e in edges:
            unique.setdefault((e["a"],e["rel"],e["b"],e["ref"]),e)
        return list(unique.values())

    def hybrid_retrieve(self,query,context=(),*,mode="hybrid",k=4,depth=2,expand=True,rerank=True):
        if mode not in ("graph","vector","hybrid"):
            raise ValueError("Unknown retrieval mode")
        terms=entity_mentions(query,self.lexicon)
        terms=list(dict.fromkeys([*terms,*context]))
        lexical=super().search(query)
        seeds=list(terms)
        if expand and lexical:
            seeds.append("CustomerIssue:"+norm(self.articles[lexical]["title"]))
        vectors=dict(self.retrieve_vector_context(query,max(k*2,6))) if mode!="graph" else {}
        edges=self.retrieve_graph_context(seeds,depth) if mode!="vector" else []
        graph_scores={}
        for edge in edges:
            score=(1 if edge["rel"]!="ISSUE_REQUIRES_ESCALATION" else .78)/edge["hop"]
            graph_scores[edge["ref"]]=max(score,graph_scores.get(edge["ref"],0))
        scores={ref:(vectors.get(ref,0)+.45*graph_scores.get(ref,0)) for ref in vectors.keys()|graph_scores.keys()}
        if rerank and mode=="hybrid":
            for ref in scores:
                if lexical and self.by_ref[ref]["issue"]==lexical:
                    scores[ref]+=.12
        ranked=sorted(scores,key=lambda ref:(-scores[ref],ref))[:k]
        return dict(entities=terms,edges=edges,refs=ranked,scores={r:round(scores[r],4) for r in ranked},
                    lexical=lexical,cosines=vectors)

    def route(self,query,bundle):
        # Both signals are needed: "unpaid" alone doesn't establish a debit.
        discrepancy="CustomerIssue:payment discrepancy"
        has_debit=re.search(r"deduct|debit|charged|taken|withdraw",query,re.I)
        mismatch=re.search(r"unpaid|not paid|fail|declin|not go through|not received",query,re.I)
        if has_debit and mismatch and any(e["a"]==discrepancy for e in bundle["edges"]):
            return "payment-discrepancy"
        if bundle["lexical"] and any(self.by_ref[r]["issue"]==bundle["lexical"] for r in bundle["refs"]):
            return bundle["lexical"]
        if bundle["refs"]:
            ref=bundle["refs"][0]
            c=self.by_ref[ref]
            tokens=set(re.findall(r"[a-z]+",query.lower()))-ENGLISH_STOP_WORDS
            coverage=sum(t in norm(c["title"]+" "+c["passage"]).split() for t in tokens)/max(1,len(tokens))
            if c["metadata"]["category"] not in ("FAQ","dialogue") and coverage>=.5 and bundle["scores"][ref]>=.50:
                return c["document_id"]
            if c["metadata"]["category"]=="FAQ" and not bundle["lexical"]:
                # Accept a strong independent semantic match; do not use
                # graph bonuses as though they were cosine similarities.
                scope=self.articles[c["issue"]].get("scope")
                if (not scope or re.search(scope,query,re.I)) and bundle.get("cosines",{}).get(ref,0)>=.65 and coverage>=.20:
                    return c["issue"]
        return None

    def search(self,query):
        return self.route(query,self.hybrid_retrieve(query))

    def related(self,bundle,relation,subject="CustomerIssue:payment discrepancy"):
        refs=dict.fromkeys(e["ref"] for e in bundle["edges"] if e["a"]==subject and e["rel"]==relation)
        return [self.by_ref[r] for r in refs]

    def valid(self,source):
        original=self.by_ref.get(source["ref"])
        return original is not None and all(original[k]==source.get(k) for k in ("issue","index","title","passage"))


if __name__=="__main__":
    index=GraphKnowledge(os.getenv("EMPATH_KB","knowledge"))
    print(index.path,len(index.records),"chunks")
