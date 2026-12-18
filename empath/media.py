from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess


@lru_cache(maxsize=1)
def transcriber():
    import whisper
    return whisper.load_model("tiny.en", device="cpu")


def transcribe(path):
    duration = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                               "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if duration.returncode or not duration.stdout.strip():
        raise ValueError("Cannot decode this recording.")
    if not 0 < float(duration.stdout) <= 300:
        raise ValueError("Please upload a recording of up to five minutes.")
    segments = transcriber().transcribe(str(path), fp16=False, language="en")["segments"]
    return [dict(text=s["text"].strip(), start=s["start"], end=s["end"], speaker="Unknown")
            for s in segments if s["text"].strip() and s["end"] > s["start"]]


def recording_turn(care, case, upload):
    with TemporaryDirectory() as temp:
        suffix = Path(upload.name).suffix.lower()
        path = Path(temp)/("recording"+suffix)
        path.write_bytes(upload.getvalue())
        rows = transcribe(path)
        return care.respond(case, " ".join(r["text"] for r in rows), rows, str(path), suffix in (".mp4", ".mov"))
