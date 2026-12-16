import json
import os
from dotenv import load_dotenv
from groq import Groq
import streamlit as st

load_dotenv()

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("🧠 AI Quiz Generator")
st.caption("Powered by Groq API free-tier models")

# Sidebar configuration
with st.sidebar:
    st.header("Settings")
    api_key = os.getenv("GROQ_API_KEY") or st.text_input(
        "Groq API Key", type="password", help="Get a key from console.groq.com"
    )
    model = st.selectbox(
        "Model",
        options=["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        index=0,
    )
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    num_questions = st.slider("Number of Questions", min_value=2, max_value=10, value=5)

topic = st.text_input("Quiz Topic", placeholder="e.g., Python Basics, World History, Photosynthesis")

SYSTEM_PROMPT = """You are a quiz generator. Return ONLY valid JSON matching this exact structure:
{
  "questions": [
    {
      "question": "Question text?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Option A",
      "explanation": "Brief explanation of why this option is correct."
    }
  ]
}
Provide exactly 4 options per question and make sure "answer" matches one of the strings in "options"."""


def generate_quiz(client: Groq, model_name: str, quiz_topic: str, level: str, count: int) -> dict:
    user_prompt = (
        f"Create a {level} multiple-choice quiz with {count} questions about: {quiz_topic}."
    )
    completion = client.chat.completions.create(
        model=model_name,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = completion.choices[0].message.content
    return json.loads(content)


if st.button("Generate Quiz", type="primary"):
    if not api_key:
        st.error("Please set `GROQ_API_KEY` in your environment or enter it in the sidebar.")
    elif not topic.strip():
        st.warning("Please enter a quiz topic.")
    else:
        with st.spinner("Generating quiz..."):
            try:
                groq_client = Groq(api_key=api_key)
                quiz_data = generate_quiz(
                    groq_client, model, topic.strip(), difficulty, num_questions
                )
                st.session_state["quiz_data"] = quiz_data
                st.session_state["submitted"] = False
            except json.JSONDecodeError:
                st.error("The model did not return valid JSON. Try generating again.")
            except Exception as exc:
                st.error(f"API error: {exc}")

if "quiz_data" in st.session_state:
    questions = st.session_state["quiz_data"].get("questions", [])
    user_choices = {}

    with st.form("quiz_form"):
        for idx, item in enumerate(questions):
            st.subheader(f"Q{idx + 1}. {item['question']}")
            user_choices[idx] = st.radio(
                "Choose an answer:",
                options=item["options"],
                key=f"q_{idx}",
                index=None,
            )
            st.divider()

        submitted = st.form_submit_button("Submit Answers")
        if submitted:
            st.session_state["submitted"] = True
            st.session_state["user_choices"] = user_choices

    if st.session_state.get("submitted"):
        choices = st.session_state.get("user_choices", {})
        score = 0
        for idx, item in enumerate(questions):
            picked = choices.get(idx)
            correct = item["answer"]
            if picked == correct:
                score += 1
                st.success(f"Q{idx + 1}: Correct! ({correct})")
            else:
                st.error(f"Q{idx + 1}: Your answer: {picked or 'None'} | Correct answer: {correct}")
            if item.get("explanation"):
                st.caption(f"Explanation: {item['explanation']}")

        st.metric("Final Score", f"{score} / {len(questions)}")