from uuid import uuid4
import streamlit as st

st.set_page_config(page_title="EmpathAI | Service desk", layout="wide")
if "owner" not in st.session_state:
    st.session_state.owner = uuid4().hex
st.sidebar.title("EmpathAI")
st.sidebar.caption("Customer service workspace")
page = st.navigation({
    "Customer": [st.Page("views/customer.py", title="Chat with support", default=True)],
    "Agent": [st.Page("views/agent.py", title="Conversation inbox"),
              st.Page("views/review.py", title="Recording & transcript lab")]
})
page.run()
