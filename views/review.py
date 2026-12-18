import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from empath.graph import peak, topics
from empath.recognition import LABELS, runtime_dir
from empath.workflow import Assistant
from empath.ui import agent_scope
from empath.media import transcribe


@st.cache_resource
def assistant(directory, checkpoints):
    return Assistant(directory)


def parse_lines(text):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        speaker, sep, body = line.partition(":")
        if not sep:
            speaker, body = "Unknown", line
        if body.strip():
            rows.append(dict(speaker=speaker.strip() or "Unknown", text=body.strip()))
    return rows


def display(result):
    rows = result["rows"]
    table = []
    for i, row in enumerate(rows, 1):
        record = {"turn": i, "speaker": row["speaker"], "transcript": row["text"],
                  "sentiment (emotion-derived)": row["sentiment"], "intent": row["intent"],
                  "topics": ", ".join(topics(row["text"]))}
        if "start" in row:
            record.update(start=row["start"], end=row["end"])
        vectors = {**row["features"], **{k: row[k] for k in ("mean", "fusion", "gnn") if k in row}}
        record.update({k: f"{peak(v)} ({max(v):.0%})" if v else "Unavailable" for k, v in vectors.items()})
        table.append(record)
    st.subheader("Recognition by turn")
    st.dataframe(table, hide_index=True)
    st.caption("Mean averages available model scores. Fusion and GNN use learned weights. Face uses the largest detected face; speaker identity is unverified.")
    key = "gnn" if "gnn" in rows[0] else "mean"
    st.line_chart(pd.DataFrame([row[key] for row in rows], columns=LABELS, index=range(1, len(rows)+1)),
                  x_label="Turn", y_label=f"{key} score")
    st.subheader("Conversation graph")
    edges = [f"  {json.dumps(a)} -> {json.dumps(b)} [label={json.dumps(v['relation'])}];"
             for a, b, v in result["graph"].edges(data=True)]
    st.graphviz_chart("digraph { rankdir=LR;\n" + "\n".join(edges) + "\n}")
    st.subheader("Escalation cues and possible context")
    for event in result["events"]:
        st.write(f"Turn {event['turn']}: {event['cue']}")
        st.dataframe(event["possible_context"], hide_index=True)
    if not result["events"]:
        st.write("No cue met the current rule.")
    st.caption("Quoted turns are candidate explanations. These cues do not establish distress or causation.")
    st.subheader("Suggested action for the agent")
    st.write(result["draft"])


st.title("EmpathAI · Conversation review")
agent_scope()
directory = runtime_dir()
report_path = directory/"metrics.json"
if report_path.exists():
    with st.expander("MELD ablation results"):
        report = json.loads(report_path.read_text())
        matched = report["matched_subset"]
        st.caption("Comparison on test turns with all three modalities available. The pretrained text model also used MELD; independence from its original training set is unverified.")
        st.dataframe(pd.DataFrame(matched).T.drop(columns="confusion", errors="ignore"))
        mode = st.selectbox("Confusion matrix · actual rows, predicted columns", list(matched))
        if "confusion" in matched[mode]:
            st.dataframe(pd.DataFrame(matched[mode]["confusion"], index=report["labels"], columns=report["labels"]))
source = st.radio("Input", ["Transcript", "Audio or video"], horizontal=True)
examples = json.loads(Path("data/support_examples.json").read_text())
upload, transcript = None, ""
if source == "Transcript":
    example = st.selectbox("Simulated conversation", list(examples))
    transcript = st.text_area("One turn per line, optionally Speaker: text", examples[example], key=example)
    document = st.file_uploader("Or upload a UTF-8 transcript (.txt)", type=["txt"])
    if document is not None:
        try:
            transcript = document.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            st.error("Save the transcript as UTF-8 text and upload it again.")
            st.stop()
else:
    upload = st.file_uploader("Conversation recording", type=["mp4", "mov", "wav", "mp3", "m4a"])
    if upload:
        video = Path(upload.name).suffix.lower() in (".mp4", ".mov")
        (st.video if video else st.audio)(upload)
    st.caption("Local Whisper supplies segment boundaries and text. Speaker identity is unknown for recordings.")
llm = st.checkbox("Use the local language model to select a support action", value=True)
if st.button("Analyze", type="primary"):
    try:
        with st.spinner("Analyzing conversation"), TemporaryDirectory() as directory:
            path, video = None, False
            if source == "Audio or video" and upload:
                suffix = Path(upload.name).suffix.lower()
                video = suffix in (".mp4", ".mov")
                path = str(Path(directory)/("input"+suffix))
                Path(path).write_bytes(upload.getvalue())
                rows = transcribe(path)
            else:
                rows = parse_lines(transcript)
            if not rows:
                st.info("Provide a transcript or a recording with audible speech.")
            else:
                versions = tuple(p.stat().st_mtime_ns for p in sorted(directory.glob("*")) if p.is_file())
                result = assistant(directory, versions).flow.invoke(dict(rows=rows, path=path, video=video, use_llm=llm))
                display(result)
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(str(exc))
