"""Check a complete live utterance against its audio before routing it to Care."""
from functools import cached_property
import logging
import os
from pathlib import Path
from threading import Lock

import numpy as np


class FinalTranscriber:
    def __init__(self):
        self.lock = Lock()

    @cached_property
    def model(self):
        import whisper
        cache = Path(os.getenv("XDG_CACHE_HOME", Path.home()/".cache"))/"whisper"
        # Do not initiate a large download in the middle of a phone call.
        for name in ("base.en", "tiny.en"):
            path = cache/(name+".pt")
            if path.is_file():
                return whisper.load_model(str(path), device="cpu")
        return None

    def transcript(self, pcm, words):
        return self.decode(pcm, words)[0]

    def decode(self, pcm, words):
        """Return the accepted text and which recognizer actually supplied it."""
        fallback = " ".join(w["word"] for w in words)
        confident_stream = words and min(w["conf"] for w in words) >= .65
        alternative = (fallback, "Vosk fallback") if confident_stream else ("", "no reliable transcript")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768
        if not samples.size or np.max(np.abs(samples)) < .004:
            return "", "no speech"
        try:
            with self.lock:
                if self.model is None:
                    return alternative
                result = self.model.transcribe(
                    samples, language="en", fp16=False, temperature=0,
                    condition_on_previous_text=False,
                )
        except (OSError, RuntimeError, ValueError):
            logging.getLogger(__name__).exception("Live second-pass transcription unavailable")
            return alternative
        segments = result["segments"]
        if segments and all(s["avg_logprob"] >= -.95 and s["no_speech_prob"] < .6 for s in segments):
            return result["text"].strip(), "Whisper"
        return alternative
