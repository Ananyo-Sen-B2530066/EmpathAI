"""Run locally with python -m streamlit run speech_demo.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import streamlit as st

from empath.graphrag.tone import (calibrate_speech, calibrate_text_only,
                                  derive_emotion_state, load_speech_calibration, plan_tone)
from empath.media import transcribe
from empath.recognition import LABELS, Recognizers, audio, runtime_text, runtime_dir


@st.cache_resource
def backend(checkpoint, directory):
    return Recognizers(checkpoint, model_dir=directory), Lock()


def peak(scores):
    return f"{LABELS[scores.index(max(scores))]} · {max(scores):.1%}"


st.set_page_config(page_title="EmpathAI · Speech lab", layout="wide")
st.title("EmpathAI · Speech lab")
st.caption(f"Emotion models: {runtime_dir().name} · Voice encoder: SpeechBrain Wav2Vec2")
st.write("Compare the words and voice in one short English utterance. "
         "These predictions can be wrong. Use a sample or your own non-sensitive recording.")
source = st.radio("Audio source", ["Sample", "Microphone", "Upload"], horizontal=True)
data = None
if source == "Sample":
    path = st.selectbox("Recording", [Path("data/audio/demo_duplicate_charge.wav"), Path("scripts/demo_password.wav")],
                        format_func=lambda p: p.stem.replace("_", " ").title())
    if path:
        data = path.read_bytes()
        st.audio(data, format="audio/wav")
else:
    clip = (st.audio_input("Record up to 20 seconds") if source == "Microphone"
            else st.file_uploader("Choose a recording up to 20 seconds", type=["wav", "mp3", "m4a"]))
    if clip:
        data = clip.getvalue()
        if source == "Upload":
            st.audio(data, format=clip.type)
st.caption("Processing runs on this computer. The first analysis downloads model weights. "
           "The temporary audio file is removed after analysis.")
if st.button("Analyze recording", type="primary", disabled=not data):
    try:
        with st.spinner("Transcribing and scoring…"), TemporaryDirectory() as tmp:
            path = Path(tmp)/"recording"
            path.write_bytes(data)
            wave = audio(path, end=21)
            if wave.numel() > 20 * 16000:
                st.error("Choose a shorter recording (20 seconds maximum).")
                st.stop()
            model, lock = backend(runtime_text(), runtime_dir())
            with lock:
                transcript = " ".join(s["text"] for s in transcribe(path))
                speech = model.speech(wave)
                text = calibrate_text_only(model.text(transcript))
        if not transcript or not speech:
            st.warning("No usable speech detected. Try a clearer recording.")
            st.stop()
        config = load_speech_calibration()
        scaled = calibrate_speech(speech) if config["enabled"] else speech
        state = derive_emotion_state(transcript, row={"features": {"text": text, "speech": speech}})
        st.subheader("Whisper transcript")
        st.text(transcript)
        for col, name, scores in zip(st.columns(3), ("Raw speech", "Calibrated speech", "Adjusted text"),
                                     (speech, scaled, text)):
            col.metric(name, peak(scores))
        st.write("**Speech effect:**", state["speech_effect"], " · **Final cue:**", state["label"])
        st.info("**Suggested opening:** " + (plan_tone(state)["prefix"] or "No extra opening"))
        if state["explicit"]:
            st.write("The transcript contains explicit wording, which takes priority over model predictions.")
        elif state["speech_effect"] == "ignored":
            st.write("The voice prediction adds no supporting evidence. The text cue stands.")
        st.caption("Explicit wording takes priority. Speech alone cannot trigger an opening or a transfer. "
                   "This lab tests the tone policy only; it creates no customer case.")
        with st.expander("Scores and thresholds"):
            st.json(dict(config=config, raw=dict(zip(LABELS, speech)), scaled=dict(zip(LABELS, scaled))))
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.info("Check FFmpeg and FFprobe, your Python environment, and network access for first use. "
                "See docs/speech-demo.md for setup.")
