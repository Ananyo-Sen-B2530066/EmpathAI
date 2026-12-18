"""Typed, closed-world extraction. Unrecognized language is searchable text, not a fact."""
import json
import re
import unicodedata

import kuzu

TYPES=set("Product Service CustomerIssue Complaint Intent ErrorCode TroubleshootingStep Policy Refund Warranty Payment Order Delivery DeliveryStatus SupportDepartment EscalationCondition Resolution Document".split())
# Subject type, controlled predicate, object type. Do not emit unused types/triples.
RULES={
    "ANSWER_LEADS_TO":("TroubleshootingStep",None,"TroubleshootingStep"),
    "PRODUCT_HAS_FEATURE":("Product","includes","Service"),
    "PRODUCT_HAS_ERROR":("Product","reports","ErrorCode"),
    "PRODUCT_REQUIRES_SERVICE":("Product","requires","Service"),
    "ISSUE_RELATES_TO_PRODUCT":("CustomerIssue","affects","Product"),
    "ISSUE_REQUIRES_TROUBLESHOOTING":("CustomerIssue","requires","TroubleshootingStep"),
    "ISSUE_RELATES_TO_POLICY":("CustomerIssue","is subject to","Policy"),
    "POLICY_GOVERNS_ACTION":("Policy","governs","Refund"),
    "ISSUE_RESOLVED_BY":("CustomerIssue","is resolved by","Resolution"),
    "ISSUE_REQUIRES_ESCALATION":("CustomerIssue","requires escalation to","EscalationCondition"),
    "PRODUCT_HAS_WARRANTY":("Product","has warranty","Warranty"),
    "PAYMENT_HAS_FAILURE_REASON":("Payment","can fail because of","CustomerIssue"),
    "DELIVERY_HAS_STATUS":("Delivery","has status","DeliveryStatus"),
    "ISSUE_CONCERNS_PAYMENT":("CustomerIssue","concerns","Payment"),
    "ISSUE_CONCERNS_ORDER":("CustomerIssue","concerns","Order"),
    "DOCUMENT_DESCRIBES_ENTITY":("Document",None,None),
    "STEP_FOLLOWS_STEP":("TroubleshootingStep",None,"TroubleshootingStep")
}


def norm(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def entity_id(kind,name):
    return kind+":"+norm(name)


def matches(text,name):
    return re.search(r"(?<!\w)"+re.escape(norm(name))+r"(?!\w)",norm(text)) is not None


def entity_mentions(text,lexicon):
    return [entity_id(kind,name) for name,(kind,*aliases) in lexicon.items()
            if any(matches(text,alias) for alias in [name,*aliases])]


def extract_graph(chunks,lexicon):
    nodes,edges={},[]
    def node(kind,name,c,aliases=()):
        if kind not in TYPES:
            raise ValueError(f"Unknown entity type {kind}")
        key=entity_id(kind,name)
        n=nodes.setdefault(key,dict(id=key,kind=kind,name=name,aliases=list(aliases),sources=[]))
        source=(c["document_id"],c["ref"])
        if source not in n["sources"]:
            n["sources"].append(source)
        return key
    def edge(a,rel,b,c,quote):
        subj,_,obj=RULES[rel]
        if nodes[a]["kind"]!=subj or (obj and nodes[b]["kind"]!=obj) or not quote or quote not in c["passage"]:
            raise ValueError("Invalid typed or ungrounded graph assertion")
        edges.append(dict(a=a,rel=rel,b=b,ref=c["ref"],quote=quote))
    previous={}
    for c in chunks:
        text=c["passage"]
        doc=node("Document",c["document_id"],c)
        if c["metadata"]["category"]=="FAQ":
            issue=node("CustomerIssue",c["title"],c,c["queries"])
            step=node("TroubleshootingStep",c["ref"],c)
            edge(doc,"DOCUMENT_DESCRIBES_ENTITY",issue,c,text)
            edge(issue,"ISSUE_REQUIRES_TROUBLESHOOTING",step,c,text)
            if issue in previous:
                edge(step,"STEP_FOLLOWS_STEP",previous[issue],c,text)
            previous[issue]=step
        mentioned=entity_mentions(text,lexicon)
        for name,(kind,*aliases) in lexicon.items():
            if entity_id(kind,name) in mentioned:
                target=node(kind,name,c,aliases)
                edge(doc,"DOCUMENT_DESCRIBES_ENTITY",target,c,text)
        # Positive, entire declarative sentences only. Keep qualifiers in quotes;
        # never promote hypothetical/negated language or mere co-occurrence.
        for sentence in re.split(r"(?<=[.!?])\s+",text):
            for rel,(subj,pred,obj) in RULES.items():
                if not pred:
                    continue
                for a in mentioned:
                    if nodes[a]["kind"]!=subj:
                        continue
                    for b in mentioned:
                        if nodes[b]["kind"]!=obj:
                            continue
                        stem=rf"{re.escape(nodes[a]['name'])} {pred} (?:the )?{re.escape(nodes[b]['name'])}"
                        if re.fullmatch(stem+r"(?: when [^.!?]+)?\.",sentence,re.I):
                            edge(a,rel,b,c,sentence)
    by_ref = {c["ref"]: c for c in chunks}
    for c in chunks:
        answers = c["metadata"].get("answers", {}).get(c["section"], {})
        for ref in answers:
            if ref not in by_ref:
                raise ValueError(f"Unknown dialogue destination {ref} from {c['ref']}")
            origin = node("TroubleshootingStep", c["ref"], c)
            destination = node("TroubleshootingStep", ref, by_ref[ref])
            edge(origin, "ANSWER_LEADS_TO", destination, c, c["passage"])
    return nodes,edges


def build_knowledge_graph(path,chunks,lexicon):
    nodes,edges=extract_graph(chunks,lexicon)
    db=kuzu.Database(str(path),buffer_pool_size=64<<20,max_num_threads=2)
    con=kuzu.Connection(db)
    try:
        con.execute("CREATE NODE TABLE Entity(id STRING,kind STRING,name STRING,aliases STRING,sources STRING,PRIMARY KEY(id))")
        con.execute("CREATE REL TABLE Fact(FROM Entity TO Entity,rel STRING,ref STRING,quote STRING)")
        for n in nodes.values():
            con.execute("CREATE (:Entity {id:$id,kind:$kind,name:$name,aliases:$aliases,sources:$sources})",
                        {**n,"aliases":json.dumps(n["aliases"]),"sources":json.dumps(n["sources"])})
        for e in edges:
            con.execute("MATCH (a:Entity {id:$a}),(b:Entity {id:$b}) CREATE (a)-[:Fact {rel:$rel,ref:$ref,quote:$quote}]->(b)",e)
    finally:
        con.close()
        db.close()
    return nodes


def traverse(path,seeds,depth=2):
    """Expand typed paths in the persisted graph, excluding document hub shortcuts."""
    if not seeds:
        return []
    db=kuzu.Database(str(path),read_only=True,buffer_pool_size=64<<20,max_num_threads=2)
    con=kuzu.Connection(db)
    seen=set(seeds)
    frontier=list(seeds)
    result=[]
    try:
        for hop in range(1,depth+1):
            cursor=con.execute("""MATCH (a:Entity)-[f:Fact]->(b:Entity)
                WHERE (a.id IN $ids OR b.id IN $ids) AND f.rel <> 'DOCUMENT_DESCRIBES_ENTITY'
                RETURN a.id,f.rel,b.id,f.ref,f.quote""",{"ids":frontier})
            following=set()
            while cursor.has_next():
                a,rel,b,ref,quote=cursor.get_next()
                result.append(dict(a=a,rel=rel,b=b,ref=ref,quote=quote,hop=hop))
                following.update([a,b])
            frontier=sorted(following-seen)
            if not frontier:
                break
            seen.update(frontier)
    finally:
        con.close()
        db.close()
    return result
