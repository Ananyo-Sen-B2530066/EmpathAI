from pathlib import Path
import streamlit as st

from .live_voice import VoiceService
from .ui import care, store

ROOT = Path(__file__).parent
widget = st.components.v2.component("empath_live_call", js=(ROOT/"voice_client.js").read_text(),
    html="""<section aria-label="Live voice support">
    <button class="call">Start live call</button> <label><input type="checkbox"> Include camera cues</label>
    <p class="status" role="status">Microphone and camera are off.</p>
    <p class="partial" aria-label="Live transcription"></p>
    <div class="history" aria-label="Live call transcript" aria-live="polite"></div></section>""",
    css=""".call{font:inherit;padding:.5rem .9rem;border:1px solid currentColor;border-radius:.55rem;
    color:inherit;background:transparent;cursor:pointer;font-weight:600}label{margin-left:.6rem}
    .status,.partial,small{font-size:.9rem}.partial{font-style:italic}.history{max-height:18rem;overflow:auto}
    .history p{white-space:pre-line}.status{margin:.5rem 0}""")


@st.cache_resource(validate=lambda backend: (type(backend) is VoiceService and
                                             backend.care is care() and backend.store is store()),
                   on_release=lambda backend: backend.server.shutdown())
def service():
    return VoiceService(store(), care())


def live_call(case):
    if case["status"] != "open":
        return
    try:
        backend = service()
    except (ImportError, OSError) as exc:
        st.caption(f"Live voice unavailable ({type(exc).__name__}). Text chat is available below.")
        return
    widget(data=dict(port=backend.port, token=backend.grant(st.session_state.owner, case["id"])),
           key="call-"+case["id"], on_finished_change=lambda: None)
