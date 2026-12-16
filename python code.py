import json
import os
from dotenv import load_dotenv
from groq import Groq
import streamlit as st

load_dotenv()

AUDIO_MODEL = "whisper-large-v3-turbo"
QUIZ_MODEL = "openai/gpt-oss-20b"

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("🧠 AI Quiz Generator")
st.caption(f"Audio transcription via `{AUDIO_MODEL}` • Quiz generation via `{QUIZ_MODEL}`")

with st.sidebar:
    st.header("Settings")
    api_key = os.getenv("GROQ_API_KEY") or st.text_input(
        "Groq API Key", type="password", help="Get a key from console.groq.com"
    )
    st.text_input("Transcription Model", value=AUDIO_MODEL, disabled=True)
    quiz_model = st.selectbox(
        "Quiz Text Model",
        options=["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        index=0,
    )
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    num_questions = st.slider("Number of Questions", min_value=2, max_value=10, value=5)

input_mode = st.radio(
    "How do you want to provide the quiz material?",
    options=["Voice / Audio Clip (whisper-large-v3-turbo)", "Text Topic"],
    horizontal=True,
)

audio_input = None
topic_text = ""

if input_mode.startswith("Voice"):
    uploaded_audio = st.file_uploader(
        "Upload an audio file",
        type=["flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"],
        help="Max 25 MB on Groq's free tier",
    )
    recorded_audio = st.audio_input("Or record a spoken topic / lecture note")
    audio_input = recorded_audio or uploaded_audio
else:
    topic_text = st.text_input(
        "Quiz Topic or Notes",
        placeholder="e.g., Python Basics, World History, Photosynthesis",
    )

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


def transcribe_audio(client: Groq, audio_file) -> str:
    audio_bytes = audio_file.getvalue()
    filename = getattr(audio_file, "name", "recording.wav") or "recording.wav"
    transcription = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=AUDIO_MODEL,
        response_format="json",
    )
    return transcription.text.strip()


def generate_quiz(
    client: Groq, model_name: str, source_material: str, level: str, count: int
) -> dict:
    user_prompt = (
        f"Create a {level} multiple-choice quiz with {count} questions based on this material:\n"
        f"{source_material}"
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
    elif input_mode.startswith("Voice") and audio_input is None:
        st.warning("Please upload an audio file or record a voice clip.")
    elif not input_mode.startswith("Voice") and not topic_text.strip():
        st.warning("Please enter a quiz topic or notes.")
    else:
        try:
            groq_client = Groq(api_key=api_key)
            if input_mode.startswith("Voice"):
                with st.spinner(f"Transcribing audio with {AUDIO_MODEL}..."):
                    transcript = transcribe_audio(groq_client, audio_input)
                st.session_state["transcript"] = transcript
                source_material = transcript
            else:
                st.session_state.pop("transcript", None)
                source_material = topic_text.strip()

            if not source_material:
                st.error("No speech or text was detected to generate a quiz.")
            else:
                with st.spinner("Generating quiz..."):
                    quiz_data = generate_quiz(
                        groq_client, quiz_model, source_material, difficulty, num_questions
                    )
                st.session_state["quiz_data"] = quiz_data
                st.session_state["submitted"] = False
        except json.JSONDecodeError:
            st.error("The model did not return valid JSON. Try generating again.")
        except Exception as exc:
            st.error(f"API error: {exc}")

if st.session_state.get("transcript"):
    with st.expander("View Audio Transcript (`whisper-large-v3-turbo`)"):
        st.write(st.session_state["transcript"])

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
