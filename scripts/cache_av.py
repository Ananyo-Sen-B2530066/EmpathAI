"""Cache frozen backbone activations using the runtime's audio and crop preprocessing."""
from pathlib import Path

import cv2
import torch

from empath.dataset import dialogues
from empath.recognition import FACE_REVISION, SPEECH_REVISION, Recognizers, audio

CACHE = Path("data/av_embeddings") / f"{FACE_REVISION}-{SPEECH_REVISION}"


@torch.inference_mode()
def extract():
    cv2.setNumThreads(2)
    rec = Recognizers()
    processor, vision, _ = rec.vision
    voice = rec.voice
    # First 16 training dialogues reserved for the downstream fusion pilot.
    for split, limit in (("train", 80), ("dev", 32), ("test", 16)):
        for d, rows in list(dialogues(split).items())[:limit]:
            path = CACHE / split / f"{d}.pt"
            if path.exists():
                continue
            for row in rows:
                media = row["media"]
                row.update(face=None, speech=None)
                if not media:
                    continue
                wave = audio(media)
                if wave.numel() >= 400 and wave.abs().max() >= 1e-5:
                    row["speech"] = voice.encode_batch(wave).cpu()
                crops = rec.video_crops(media)
                if crops:
                    inputs = processor(images=crops, return_tensors="pt").to(rec.device)
                    row["face"] = vision.vit(**inputs).last_hidden_state[:, 0].cpu().clone()
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(rows, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(split, d, len(rows), flush=True)


if __name__ == "__main__":
    extract()
