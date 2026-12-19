from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter

from .audio import file_blocks, microphone, retain
from .report import elapsed, yes


@lru_cache(maxsize=1)
def recognizers():
    from empath.recognition import Recognizers, runtime_dir, runtime_text
    return Recognizers(runtime_text(), model_dir=runtime_dir())


@contextmanager
def camera(source=0):
    import cv2
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video source {source}. Check camera permission or file path.")
        yield cap
    finally:
        cap.release()


def face(frame, number, report):
    import cv2
    from PIL import Image
    from empath.recognition import LABELS
    start = perf_counter()
    model = recognizers()
    _, _, detector = model.vision
    boxes = detector.detectMultiScale(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),1.1,5,minSize=(30,30))
    report.event("FACE","Detection completed", frame=number, count=len(boxes), detected=bool(len(boxes)))
    for i,(x,y,w,h) in enumerate(boxes,1):
        crop = Image.fromarray(cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2RGB))
        before = perf_counter()
        report.event("FACE_MODEL","Inference started", frame=number, face=i)
        scores = dict(zip(LABELS,model.expression([crop])))
        label = max(scores,key=scores.get)
        report.event("FACE_MODEL","Expression prediction", frame=number, face=i, label=label,
                     confidence=scores[label],scores=scores,inference_ms=elapsed(before))
    report.event("CAMERA","Frame processed", frame=number,duration_ms=elapsed(start))
    return len(boxes)


def facial_test(report):
    if not yes("Allow this test to open your default camera?"):
        return "skipped"
    count = 0
    with camera() as cap:
        number = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                raise OSError("Camera opened but returned no frame")
            number += 1
            report.event("CAMERA","Frame captured",frame=number)
            count += face(frame,number,report)
            if not yes("Capture another frame?"):
                return "pass" if count else "inconclusive"


def speech(pcm, report):
    import numpy as np
    import torch
    from empath.recognition import ALIASES, LABELS
    start = perf_counter()
    x = torch.from_numpy(np.frombuffer(pcm,"<i2").astype("float32")/32768)
    report.event("SPEECH_MODEL","Inference started", seconds=len(x)/16000)
    result = recognizers().speech(x)
    if result is None:
        raise ValueError("Speech model rejected silent or too-short audio")
    names = recognizers().voice.hparams.label_encoder.ind2lab.values()
    scores = {n:result[LABELS.index(ALIASES.get(n,n))] for n in names}
    label = max(scores,key=scores.get)
    report.event("SPEECH_MODEL","Emotion prediction",label=label,confidence=scores[label],
                 scores=scores,duration_ms=elapsed(start))
    return scores


def speech_test(report):
    save = yes("Save raw research audio?")
    turn = 0
    while True:
        path = input("Audio file, Enter for microphone, or /end: ").strip()
        if path == "/end":
            return "pass" if turn else "skipped"
        pcm = b"".join(file_blocks(path) if path else microphone())
        speech(pcm,report)
        turn += 1
        if save:
            retain(pcm,report,turn)
        if not yes("Test another utterance?"):
            return "pass"
