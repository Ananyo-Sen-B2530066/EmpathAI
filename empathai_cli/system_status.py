from importlib.util import find_spec
import os
from pathlib import Path
import shutil


def status():
    groups = {
        "Facial expression":["torch","transformers","cv2"],
        "Speech emotion":["torch","speechbrain","torchaudio"],
        "Live ASR":["vosk","whisper","sounddevice"],
        "Graph-RAG":["faiss","kuzu","sentence_transformers","sklearn"],
        "Customer care":["langgraph","transformers"],
    }
    result = {}
    for name, modules in groups.items():
        missing = [m for m in modules if find_spec(m) is None]
        result[name] = "missing: "+", ".join(missing) if missing else "packages present (inference not tested)"
    model = Path(os.getenv("EMPATH_ASR_MODEL","models/vosk-model-small-en-us-0.15"))
    result["Vosk weights"] = str(model) if (model/"am/final.mdl").exists() else f"missing: {model}"
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home()/".cache"))/"whisper"
    result["Whisper second pass"] = next((p for p in ("base.en","tiny.en") if (cache/(p+".pt")).exists()), "not cached")
    result["TTS executable"] = shutil.which("say") or shutil.which("espeak-ng") or "unavailable"
    return result
