from collections import Counter
from time import perf_counter

from .asr import ASR, rates
from .audio import file_blocks, microphone, Playback
from .emotions import camera, face, speech
from .report import elapsed, yes
from .service import session, turn


def integration(report):
    import numpy as np
    results = {}

    def check(name,fn,enabled=True):
        start = perf_counter()
        detail = ""
        try:
            if enabled:
                fn()
                status = "pass"
            else:
                status = "skipped"
        except (ModuleNotFoundError, FileNotFoundError, OSError) as exc:
            status, detail = "unavailable", str(exc)
        except Exception as exc:
            status, detail = "fail", f"{type(exc).__name__}: {exc}"
        results[name] = status
        report.event("CHECK",name,status=status,detail=detail,duration_ms=elapsed(start))

    def camera_check():
        with camera() as cap:
            if not cap.read()[0]:
                raise OSError("Camera returned no frame")

    def face_check():
        import cv2
        with camera("data/videos/customer_call.mp4") as cap:
            for i in range(30):
                cap.set(cv2.CAP_PROP_POS_MSEC,i*500)
                ok,frame = cap.read()
                if not ok:
                    break
                if face(frame,i+1,report):
                    return
        raise ValueError("No face prediction from sample video")

    clip = "data/audio/demo_duplicate_charge.wav"

    def recognition():
        _,_,text,_ = ASR().recognize(file_blocks(clip),report)
        reference = "I was charged twice for the same purchase. Can you help me?"
        report.event("METRICS","Recorded fixture",reference=reference,final=text,**rates(reference,text))
        if "twice" not in text.lower():
            raise ValueError("Lost the duplicate-charge detail")

    def service_check():
        with session(report) as (care,case):
            case = turn(care,case,"My payment was deducted but my order shows unpaid.",report)
            msg = case["messages"][-1]
            if msg["action"]!="graph_answer" or not msg.get("evidence"):
                raise ValueError("Missing grounded payment answer")
            def generation():
                if msg["engine"] not in ("local FLAN-T5","local FLAN-T5 (grounded draft)","configured API"):
                    raise ValueError(f"Fallback used: {msg['engine']}")
            check("LLM generation",generation)
            case = turn(care,case,"The debit is posted.",report)
            if not case["ticket"] or case["issue"]!="payment-discrepancy":
                raise ValueError("Follow-up lost issue or failed to queue review")

    def silence():
        try:
            speech(bytes(32000),report)
        except ValueError as exc:
            if "silent" in str(exc):
                return
            raise
        raise ValueError("Silent audio accepted")

    def synthesize():
        from empath.live_voice import synthesized_audio
        with synthesized_audio("Testing the service desk.") as wav:
            block = wav.readframes(wav.getframerate())
            if not block or not np.any(np.frombuffer(block,dtype="<i2")):
                raise ValueError("TTS produced no audible signal")

    def play():
        playback = Playback("Audio output test.",report)
        playback.thread.join()
        if playback.error:
            raise playback.error

    check("Camera capture",camera_check,yes("Test the physical camera?"))
    check("Microphone capture",lambda: b"".join(microphone()),yes("Test the physical microphone?"))
    check("Pretrained face inference (sample video)",face_check)
    check("Pretrained speech emotion (sample audio)",lambda: speech(b"".join(file_blocks(clip)),report))
    check("Streaming and final ASR (sample audio)",recognition)
    check("Graph retrieval, verified answer, and conversation memory",service_check)
    if "LLM generation" not in results:
        check("LLM generation",lambda: None,False)
    check("Invalid audio recovery",silence)
    check("TTS synthesis",synthesize)
    check("Speaker playback",play,yes("Play a short speaker test?"))
    report.event("SUMMARY","Integration results",checks=results,counts=dict(Counter(results.values())))
    if "fail" in results.values():
        return "fail"
    return "partial" if any(s!="pass" for s in results.values()) else "pass"
