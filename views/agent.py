import pandas as pd
import streamlit as st

from empath.graph import conversation, peak
from empath.ui import agent_scope, store

st.title("Agent desk")
scope = agent_scope()
db = store()
queue = st.radio("Queue", ["Active", "Completed"], horizontal=True)
cases = [c for c in db.list(scope) if (c["status"] == "resolved") == (queue == "Completed")]
st.button("Refresh inbox")
if not cases:
    st.info("There are no conversations in this queue.")
    st.stop()
by_id = {c["id"]: c for c in cases}
key = st.selectbox("Conversation", list(by_id),
                   format_func=lambda k: f"{k[:8]} · {by_id[k]['status']} · {by_id[k]['issue'] or 'Unclassified'}")
case = by_id[key]
st.caption(f"Status: {case['status']}  ·  Issue: {case['issue'] or 'Unclassified'}  ·  Latest intent: {case.get('last_intent','—')}")
if case["ticket"]:
    with st.expander("Handoff summary · "+case["ticket"]["id"], expanded=True):
        st.json(case["ticket"])
timeline, insights = st.tabs(["Conversation", "Supporting analysis"])
with timeline:
    for msg in case["messages"]:
        with st.chat_message("user" if msg["role"] == "customer" else "assistant"):
            st.caption(msg["role"].title()+" · "+msg.get("at",""))
            st.text(msg["text"])
            if msg.get("source"):
                st.caption(msg["source"]["ref"])
            if msg.get("style"):
                st.caption(f"Response tone · {msg['style'].get('label','neutral')} cue")
            if msg.get("paths"):
                with st.expander("Knowledge graph evidence"):
                    st.dataframe(msg["paths"],hide_index=True)
with insights:
    if case.get("knowledge_memory"):
        with st.expander("Session knowledge and step outcomes"):
            st.json(case["knowledge_memory"])
    if case.get("analysis_note"):
        st.info(case["analysis_note"])
    if case.get("emotion_state"):
        with st.expander("Response-side emotion cue", expanded=False):
            st.json(case["emotion_state"])
            if case.get("emotion_history"):
                st.caption("Recent response-side emotion trend · optional and uncertain cues, never service facts.")
    table = []
    for i, r in enumerate(case["rows"], 1):
        row = {"turn": i, "speaker": r["speaker"], "transcript": r["text"], "intent": r["intent"],
               "sentiment": r["sentiment"], "start (s)": r.get("start"), "end (s)": r.get("end")}
        for k, v in {**r["features"], "fusion": r.get("fusion"), "gnn": r.get("gnn")}.items():
            row[k] = f"{peak(v)} ({max(v):.0%})" if v else "Unavailable"
        table.append(row)
    if table:
        st.dataframe(table, hide_index=True)
        graph, _ = conversation(case["rows"])
        st.caption("Conversation graph · chronological, speaker, topic and predicted-emotion relationships")
        st.dataframe(pd.DataFrame([{"from": a, "to": b, **d} for a,b,d in graph.edges(data=True)]), hide_index=True)
    st.caption("Escalation cues and candidate explanations; predictions do not establish the customer’s emotional state.")
    for event in case["events"]:
        st.write(f"Turn {event['turn']} · {event['cue']}")
        st.dataframe(event["possible_context"], hide_index=True)
    st.write(f"Unresolved signals: {case['failures']}")
    st.write("Suggested response:", case["recommendation"] or "Ask what outcome would help.")
try:
    if case["status"] in ("open", "waiting") and st.button("Take over conversation", type="primary"):
        db.agent(case, "take")
        st.rerun()
    if case["status"] == "agent":
        if text := st.chat_input("Reply as human support"):
            db.agent(case, "reply", text)
            st.rerun()
        if st.button("Mark completed"):
            db.agent(case, "close")
            st.rerun()
except ValueError as exc:
    st.error(str(exc))
