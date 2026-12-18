"""Utterance-level probability features in MELD label order."""
from functools import cached_property
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (AutoImageProcessor, AutoModelForImageClassification,
                          AutoModelForSequenceClassification, AutoTokenizer)

LABELS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
MODES = ("face", "speech", "text")
ALIASES = {"angry": "anger", "happy": "joy", "sad": "sadness", "ang": "anger",
           "neu": "neutral", "hap": "joy"}
TEXT = "j-hartmann/emotion-english-distilroberta-base"
TEXT_REVISION = "0e1cd914e3d46199ed785853e12b57304e04178b"
UI_MODELS = Path("models/meld_ui")
TUNED_LAYERS = ("roberta.encoder.layer.5.", "classifier.")
FACE = "trpakov/vit-face-expression"
SPEECH = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"


def runtime_dir():
    return Path(os.getenv("EMPATH_MODELS") or UI_MODELS)


def runtime_text():
    directory = runtime_dir()
    if directory.resolve() == UI_MODELS.resolve():
        return str(directory/"text.safetensors")
    for name in ("fusion.pt", "gnn.pt"):
        if (directory/name).is_file():
            return torch.load(directory/name, map_location="cpu", weights_only=True)["text_model"]
    return TEXT


def snapshot(name, **kwargs):
    if Path(name).is_dir():
        return str(name)
    try:
        return snapshot_download(name, local_files_only=True, **kwargs)
    except FileNotFoundError:
        return snapshot_download(name, **kwargs)


def aligned(values, names):
    result = [0.] * len(LABELS)
    for score, name in zip(values, names, strict=True):
        result[LABELS.index(ALIASES.get(name, name))] += float(score)
    return result


def audio(path, start=0., end=None):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path)]
    if end is not None:
        cmd.extend(["-t", str(end-start)])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode and b"does not contain any stream" not in proc.stderr:
        raise ValueError(proc.stderr.decode(errors="replace"))
    return torch.from_numpy(np.frombuffer(proc.stdout, dtype="<f4").copy())


class Recognizers:
    def __init__(self, text_model=TEXT):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.text_model = text_model

    @cached_property
    def language(self):
        overlay = str(self.text_model).endswith(".safetensors")
        if overlay and not Path(self.text_model).is_file():
            raise FileNotFoundError(f"Missing tuned layers: {self.text_model}. Restore them or set EMPATH_MODELS=models/research.")
        path = snapshot(TEXT if overlay else self.text_model,
                        **({"revision": TEXT_REVISION} if overlay else {}),
                        allow_patterns=["*.json", "*.safetensors", "pytorch_model.bin", "merges.txt"])
        model = AutoModelForSequenceClassification.from_pretrained(path)
        if overlay:
            from safetensors.torch import load_file
            layers = load_file(str(self.text_model))
            state = model.state_dict()
            if set(layers) != {k for k in state if k.startswith(TUNED_LAYERS)}:
                raise ValueError("Incomplete or incompatible MELD text layers")
            model.load_state_dict({**state, **layers})
        return AutoTokenizer.from_pretrained(path), model.to(self.device).eval()

    @cached_property
    def vision(self):
        path = snapshot(FACE)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        return (AutoImageProcessor.from_pretrained(path),
                AutoModelForImageClassification.from_pretrained(path).to(self.device).eval(), cascade)

    @cached_property
    def voice(self):
        from speechbrain.inference.interfaces import foreign_class
        path = snapshot(SPEECH, revision="117a9c3dff08be81a3628eecf6a66b547ec1659b")
        return foreign_class(source=path, pymodule_file="custom_interface.py",
                             classname="CustomEncoderWav2vec2Classifier", savedir="models/speechbrain",
                             overrides={"pretrained_path": path}, run_opts={"device": self.device}).eval()

    @torch.inference_mode()
    def text(self, utterance):
        if not utterance.strip():
            return None
        tokenizer, model = self.language
        inputs = tokenizer(utterance, truncation=True, max_length=256, return_tensors="pt")
        scores = model(**inputs.to(self.device)).logits[0].softmax(-1).tolist()
        return aligned(scores, [model.config.id2label[i] for i in range(len(scores))])

    @torch.inference_mode()
    def speech(self, waveform):
        if waveform.numel() < 400 or waveform.abs().max() < 1e-5:
            return None
        model = self.voice
        scores = model.classify_batch(waveform[None])[0].reshape(-1)
        names = model.hparams.label_encoder.ind2lab
        return aligned(scores.tolist(), [names[i] for i in range(len(scores))])

    def face_crop(self, frame):
        _, _, detector = self.vision
        boxes = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(30,30))
        if not len(boxes):
            return None
        x,y,w,h = max(boxes, key=lambda b: b[2]*b[3])
        return Image.fromarray(cv2.cvtColor(frame[y:y+h,x:x+w], cv2.COLOR_BGR2RGB))

    @torch.inference_mode()
    def expression(self, crops):
        processor, model, _ = self.vision
        inputs = processor(images=crops, return_tensors="pt").to(self.device)
        scores = model(**inputs).logits.softmax(-1).mean(0).tolist()
        return aligned(scores, [model.config.id2label[i] for i in range(len(scores))])

    def face_frame(self, frame):
        crop = self.face_crop(frame)
        return self.expression([crop]) if crop is not None else None

    @torch.inference_mode()
    def face(self, path, start=0., end=None):
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                return None
            stop = min(end or float("inf"), cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps)
            crops = []
            for t in np.arange(start, stop, 1.):
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                crop = self.face_crop(frame)
                if crop is not None:
                    crops.append(crop)
            return self.expression(crops) if crops else None
        finally:
            cap.release()

    def extract(self, text, path=None, start=0., end=None, video=True):
        return {"text": self.text(text),
                "face": self.face(path, start, end) if path and video else None,
                "speech": self.speech(audio(path, start, end)) if path else None}
