import os
import secrets
import streamlit as st

from .care import Care
from .cases import CaseStore
from .media import recording_turn


@st.cache_resource(validate=lambda db: type(db) is CaseStore)
def store():
    return CaseStore()


@st.cache_resource(validate=lambda assistant: type(assistant) is Care)
def care():
    return Care(os.getenv("EMPATH_KB", "knowledge"))


def customer_turn(case, text, upload):
    updated = recording_turn(care(), case, upload) if upload else care().respond(case, text)
    return store().save(updated)


def agent_scope():
    secret = os.getenv("EMPATH_AGENT_PASSWORD")
    if not secret:
        st.caption("Demo agent view · only conversations from this browser session are visible.")
        return st.session_state.owner
    if not st.session_state.get("agent_authenticated"):
        password = st.text_input("Agent password", type="password")
        if st.button("Sign in") and secrets.compare_digest(password.encode(), secret.encode()):
            st.session_state.agent_authenticated = True
            st.rerun()
        st.stop()
    if st.sidebar.button("Sign out of agent desk"):
        st.session_state.agent_authenticated = False
        st.rerun()
    return None
