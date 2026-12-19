"""Build a standalone HTML walkthrough and a small source bundle from the project root."""
import base64
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from empath.graphrag.tone import (calibrate_speech, calibrate_text_only,
                                  derive_emotion_state, plan_tone)
from empath.media import transcribe
from empath.recognition import LABELS, Recognizers, audio, UI_MODELS, AV_MODELS


def score(values):
    return f"{LABELS[values.index(max(values))].title()} · {max(values):.1%}" if values else "Unavailable"


def example(name, transcript, text, voice, note, clip=None):
    state = derive_emotion_state(transcript, row={"features": {"text": text, "speech": voice}})
    return dict(name=name, transcript=transcript, text=score(text), raw=score(voice),
                scaled=score(calibrate_speech(voice)), effect=state["speech_effect"],
                opening=plan_tone(state)["prefix"] or "No extra opening", note=note, clip=clip)


def build():
    calibration = AV_MODELS/"speech_calibration.json"
    os.environ["EMPATH_SPEECH_CALIBRATION"] = str(calibration)
    config = json.loads(calibration.read_text())
    rec = Recognizers(str(UI_MODELS/"text.safetensors"), model_dir=AV_MODELS)
    examples = []
    for path in (Path("data/audio/demo_duplicate_charge.wav"), Path("scripts/demo_password.wav")):
        transcript = " ".join(s["text"] for s in transcribe(path))
        examples.append(example(path.stem.replace("_", " ").title(), transcript,
                                calibrate_text_only(rec.text(transcript)), rec.speech(audio(path)),
                                "Recorded result from Whisper, the text classifier and SpeechBrain. "
                                "Listen for transcript errors. This synthetic voice has no ground-truth emotion.",
                                "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode()))
    anger = [1., 0, 0, 0, 0, 0, 0]
    joy = [0, 0, 0, 1., 0, 0, 0]
    neutral = [0, 0, 0, 0, 1., 0, 0]
    negative = calibrate_text_only(anger)
    message = "I can’t get into my account."
    for name, transcript, text, voice, note in [
        ("Speech alone", message, neutral, anger, "A negative voice prediction cannot add an apology on its own."),
        ("Agreement", message, negative, anger, "Speech reinforces the negative text cue. A single turn never earns an early offer."),
        ("Neutral voice", message, negative, neutral, "Neutral speech leaves the text opening intact."),
        ("Conflict", message, negative, joy, "A confident joy prediction conflicts with the negative text cue. The opening stays neutral."),
        ("Timeout", message, negative, None, "The live call uses text after the wait expires. Older audio cannot confirm this turn."),
        ("Explicit wording", "I’m frustrated. " + message, negative, joy, "The customer’s words take priority over both models.")]:
        examples.append(example(name, transcript, text, voice, note))
    test = config["test"]
    data = dict(examples=examples, benchmark=(
        f"MELD pilot · {test['raw']['count']:,} acted utterances. Scaling changed expected calibration error "
        f"from {test['raw']['ece']:.3f} to {test['calibrated']['ece']:.3f}. "
        f"Accuracy stayed at {test['raw']['accuracy']:.1%}. Scores are estimates, not proof of emotion."))
    out = Path("demo/EmpathAI.html")
    template = Path("scripts/speech_demo.html").read_text()
    out.parent.mkdir(exist_ok=True)
    out.write_text(template.replace("/*DATA*/", json.dumps(data).replace("<", "\\u003c")), encoding="utf-8")
    with ZipFile("demo/EmpathAI.zip", "w", ZIP_DEFLATED) as bundle:
        bundle.write(out, "EmpathAI.html")
        bundle.write("docs/speech-demo.md", "README.md")
        for file in ("speech_demo.py", "requirements-demo.txt", "empath/recognition.py",
                     "empath/media.py", "empath/graphrag/__init__.py", "empath/graphrag/tone.py",
                     "models/research/speech_calibration.json", "scripts/demo_password.wav",
                     "models/meld_av/heads.json", "models/meld_av/speech_calibration.json",
                     "models/meld_av/face.safetensors", "models/meld_av/speech.safetensors",
                      "models/meld_ui/text.safetensors", "data/audio/demo_duplicate_charge.wav"):
            bundle.write(file)


if __name__ == "__main__":
    build()
