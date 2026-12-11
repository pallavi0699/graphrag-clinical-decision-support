import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st

from src.retrieval.retrieval_engine import KGEngine
from src.retrieval.agent import ClinicalAgent
from src.app.followup_chat import build_disorder_context, answer_followup_question


from src.settings import NEO4J_URI, NEO4J_USER, NEO4J_PASS


@st.cache_resource
def load_services():
    kg = KGEngine(NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    agent = ClinicalAgent(kg, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    return kg, agent


kg, agent = load_services()

st.set_page_config(
    page_title="Clinical Decision Support",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Hybrid Knowledge Graph Clinical Decision Support")
st.write(
    "Enter a clinical case, review the diagnosis output, and ask follow-up questions in natural language."
)

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_case_text" not in st.session_state:
    st.session_state.last_case_text = ""


case_text = st.text_area(
    "Enter Clinical Case Text",
    height=220,
    placeholder="Example: A child presents with inattention, hyperactivity, impulsive behavior at school and home..."
)

if st.button("Analyze Case", type="primary"):
    if not case_text.strip():
        st.warning("Please enter a clinical case.")
    else:
        with st.spinner("Analyzing case..."):
            result = agent.run_pipeline(case_text)

        st.session_state.last_case_text = case_text

        if not result:
            st.session_state.analysis_result = None
            st.session_state.chat_history = []
            st.error("No diagnosis found.")
        else:
            st.session_state.analysis_result = result
            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "content": (
                        "Diagnosis completed. You can now ask follow-up questions about the case, "
                        "the predicted disorder, possible alternatives, treatment options, or reasoning."
                    )
                }
            ]
            st.success("Diagnosis completed successfully.")

result = st.session_state.analysis_result

if result:
    ranked = result.get("ranked", [])
    top_disorder = ranked[0]["disorder"] if ranked else "Unknown"

    st.subheader("🩺 Top Ranked Diagnoses")
    if ranked:
        for r in ranked:
            st.write(f"**{r['disorder']}** — Confidence: {r['confidence']}")
    else:
        st.write("No ranked diagnoses available.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💊 Suggested Medications")
        if result.get("drugs"):
            for d in result["drugs"]:
                st.write(f"- {d}")
        else:
            st.write("No medications found.")

        st.subheader("🧘 Treatment Guidelines")
        if result.get("treatments"):
            for t in result["treatments"]:
                st.write(f"- {t}")
        else:
            st.write("No treatments found.")

    with col2:
        st.subheader("🧠 Clinical Reasoning")
        st.write(result.get("reasoning", "Clinical reasoning unavailable."))

    with st.expander("Debug retrieval evidence"):
        st.write("Matched phrases:")
        st.json(result.get("phrases", []))

        st.write("Matched symptoms:")
        st.json(result.get("symptoms", []))

        st.write("Matched criteria:")
        st.json(result.get("criteria", []))

        st.write("Top diagnosis evidence:")
        st.json(result.get("best_evidence", {}))

    st.markdown("---")
    st.subheader(f"💬 Ask Follow-up Questions About the Case / {top_disorder}")

    with st.expander("Examples of useful follow-up questions"):
        st.write("- Does the reasoning support the top diagnosis?")
        st.write("- What diagnosis seems most clinically consistent here?")
        st.write("- What treatment options are available?")
        st.write("- Are there any medications suggested?")
        st.write("- What alternative diagnoses should be considered?")
        st.write("- Is there anything concerning in this presentation?")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("Ask a follow-up question...")

    if user_question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        context = build_disorder_context(
            result=result,
            case_text=st.session_state.last_case_text
        )

        with st.chat_message("assistant"):
            with st.spinner("Generating answer..."):
                answer = answer_followup_question(user_question, context)
                st.markdown(answer)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })