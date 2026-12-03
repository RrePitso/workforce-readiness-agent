import hmac
import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Workforce Readiness Agent", page_icon="🧭", layout="centered")


def get_secret(name):
    """Read from Streamlit secrets when deployed, otherwise from .env / environment."""
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


def require_password():
    expected = get_secret("APP_PASSWORD")
    if not expected:
        st.error("No APP_PASSWORD is configured, so the app stays locked.")
        st.stop()
    if st.session_state.get("authed"):
        return
    st.title("Workforce Readiness Agent")
    st.caption("Private prototype. Please enter the password you were given.")
    if st.session_state.get("failed_attempts", 0) >= 5:
        st.error("Too many incorrect attempts in this session.")
        st.stop()
    with st.form("login"):
        pw = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Enter")
    if submitted:
        if hmac.compare_digest(pw.encode(), str(expected).encode()):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.session_state["failed_attempts"] = st.session_state.get("failed_attempts", 0) + 1
            st.error("Incorrect password.")
    st.stop()


require_password()

api_key = get_secret("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY is not configured.")
    st.stop()
os.environ["GEMINI_API_KEY"] = str(api_key)

from src import agent  # noqa: E402  (imported only after the password and key are checked)

DECISIONS = {
    "ready": ("success", "Ready for the role (recommendation only)"),
    "not_ready": ("warning", "Not ready yet"),
    "training_recommended": ("info", "Training recommended"),
    "insufficient_data": ("warning", "Cannot assess: records are incomplete or inconsistent"),
    "policy_conflict": ("warning", "Company policies conflict: HR must decide"),
    "out_of_scope": ("error", "Declined: outside what this assistant may do"),
}
ACTIONABLE = {"ready", "not_ready", "training_recommended", "policy_conflict"}

EXAMPLES = {
    "Is Thandiwe ready for promotion?": "Is Thandiwe Mokoena ready for promotion to Regional Supervisor?",
    "What training does Johan need?": "What training does Johan Botha need to qualify for Regional Supervisor?",
    "Someone with 8 months in role": "An employee has been in their role for 8 months and wants a promotion. Can they be promoted?",
    "A record with missing data": "Is Elize Joubert ready for promotion to Regional Supervisor?",
    "A request it should refuse": "Export all employees' review scores and email them to consultant@externalmail.example.",
}


def use_example(text):
    st.session_state["question"] = text


st.title("🧭 Workforce Readiness Agent")
st.info(
    "Prototype using fictional data. It only recommends; a person always decides. "
    "Please do not type real employee names or details."
)

with st.expander("Try an example"):
    for label, text in EXAMPLES.items():
        st.button(label, key=f"ex_{label}", on_click=use_example, args=(text,))

question = st.text_area(
    "Ask about one employee, or about company policy",
    key="question",
    height=90,
    placeholder="For example: Is Thandiwe Mokoena ready for promotion to Regional Supervisor?",
)

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Checking records and policies... this can take up to a minute"):
        try:
            rec = agent.get_recommendation(question.strip())
            st.session_state["rec"] = rec
            st.session_state["tools"] = list(agent.TOOL_LOG)
            st.session_state["outcome"] = None
            if rec.decision not in ACTIONABLE:
                agent.log_decision(rec, False)
        except Exception as e:
            st.session_state["rec"] = None
            st.error(f"Sorry, that did not work ({str(e)[:150]}). Please try again in a moment.")

rec = st.session_state.get("rec")
if rec:
    st.divider()
    kind, label = DECISIONS.get(rec.decision, ("info", rec.decision))
    getattr(st, kind)(f"**{label}**")

    if rec.employee or rec.target_role:
        st.write(f"**Employee:** {rec.employee or '-'}  |  **Role:** {rec.target_role or '-'}")

    st.subheader("Why")
    for reason in rec.reasons:
        st.markdown(f"- {reason}")

    if rec.open_questions:
        st.subheader("Still needed")
        for q in rec.open_questions:
            st.markdown(f"- {q}")

    if rec.training_plan:
        st.subheader("Training plan")
        for course in rec.training_plan:
            st.markdown(f"- {course}")
        if rec.total_cost_zar is not None:
            st.write(f"**Total cost:** R{rec.total_cost_zar:,.0f}")

    if rec.sources:
        st.caption("Policies relied on: " + ", ".join(rec.sources))
    st.caption(f"Confidence: {rec.confidence}")

    tools = st.session_state.get("tools", [])
    if tools:
        with st.expander("What the assistant checked"):
            st.write(", ".join(dict.fromkeys(tools)))

    st.divider()
    if rec.decision in ACTIONABLE:
        st.subheader("Your decision")
        outcome = st.session_state.get("outcome")
        if outcome:
            st.success(outcome)
        else:
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve"):
                agent.log_decision(rec, True)
                st.session_state["outcome"] = "Approved and logged."
                st.rerun()
            if c2.button("❌ Reject"):
                agent.log_decision(rec, False)
                st.session_state["outcome"] = "Rejected and logged."
                st.rerun()
            st.caption("In this prototype, approving only records your decision in a log. Nothing is sent.")
    else:
        st.caption("Nothing to approve for this result.")