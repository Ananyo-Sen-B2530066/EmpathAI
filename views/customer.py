import streamlit as st
import os

from empath.ui import care, customer_turn, store
from empath.voice_widget import live_call

st.title("Customer care")
st.caption("EmpathAI · Sample service desk")
if os.getenv("EMPATH_MODE") == "api":
    st.caption("API mode: recent messages and the retrieved passage may be sent to the configured language-model provider.")
db = store()
if "case_id" not in st.session_state:
    st.session_state.case_id = db.create(st.session_state.owner)["id"]
case = db.get(st.session_state.case_id, st.session_state.owner)
left, right = st.columns([3, 1])
left.caption(f"Conversation {case['id'][:8]} · {case['status']}")
if right.button("New conversation"):
    st.session_state.case_id = db.create(st.session_state.owner)["id"]
    st.rerun()
if not case["messages"]:
    st.info("How can I help? Ask about an invoice, sign-in trouble, delivery, or our demo service.")
if case["status"] == "waiting":
    st.info("You’re waiting for a human representative. Messages go to the agent inbox; the AI is paused.")
    if st.button("Leave queue and return to AI", type="primary"):
        try:
            db.save(care().resume(case))
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
elif case["status"] == "agent":
    st.info("A human representative has taken over. Use chat to reply.")
elif case["status"] == "open":
    st.caption("For a two-way conversation with the AI, start a live call and allow microphone access.")
    live_call(case)
for message in case["messages"]:
    customer = message["role"] == "customer"
    with st.chat_message("user" if customer else "assistant"):
        st.caption({"customer": "You", "representative": "Human support", "assistant": "EmpathAI"}[message["role"]])
        st.text(message["text"])
        for source in message.get("evidence") or ([message["source"]] if message.get("source") else []):
            with st.expander("Source · "+source["title"]):
                st.text(source["ref"]+"\n"+source["passage"])
closed = case["status"] == "resolved"
left, right = st.columns(2)
handoff = left.button("Request a human", disabled=case["status"] != "open")
right.button("Refresh conversation")
with st.expander("Send a voice or video message"):
    voice = st.audio_input("Record a voice message", key="mic-"+case["id"])
    upload = st.file_uploader("Choose a recording", type=["mp4","mov","wav","mp3","m4a"], key=case["id"])
    if voice and upload:
        st.info("Choose one recording: clear the upload or delete the microphone recording.")
    attachment = voice or upload
    send_recording = st.button("Send recording", disabled=closed or not attachment or bool(voice and upload))
text = st.chat_input("Write a message", disabled=closed)
if handoff or text or send_recording:
    try:
        with st.spinner("Working on your message…"):
            customer_turn(case, "Please connect me to a human agent." if handoff else text,
                          attachment if send_recording else None)
        st.rerun()
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))
