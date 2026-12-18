from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from .asr import ASR
from .audio import microphone, Playback, retain
from .emotions import camera, face, speech
from .report import console, yes
from .service import session, turn


def voice_test(report):
    console.print("Use headphones for voice interruption. Ctrl+C pauses the call. "
                  "Say / type a correction during transcript review. Use /end to finish.")
    if not yes("Open microphone for this conversation?"):
        return "skipped"
    save = yes("Keep raw audio for research?")
    review = yes("Review every transcript before answering?")
    asr = ASR()
    with ExitStack() as stack:
        care,case = stack.enter_context(session(report))
        cap = None
        if yes("Enable camera for expression predictions?"):
            try:
                cap = stack.enter_context(camera())
            except OSError as exc:
                report.event("WARNING","Camera unavailable; continuing with audio",error=str(exc))
        pool = stack.enter_context(ThreadPoolExecutor(1))
        job = None
        playback = None
        number = 0

        def enrich(pcm,frame,n):
            for fn,args in [(speech,(pcm,report)),(face,(frame,n,report))]:
                if fn is face and frame is None:
                    continue
                try:
                    fn(*args)
                except Exception as exc:
                    report.event("WARNING","Optional emotion inference failed",module_name=fn.__name__,error=str(exc))

        try:
            while case["status"]=="open":
                try:
                    pcm,_,text,unsure = asr.recognize(microphone(lambda: playback and playback.stop.set()),report)
                    if playback:
                        playback.interrupt()
                except (KeyboardInterrupt,TimeoutError):
                    if playback:
                        playback.interrupt()
                    if input("Paused. Enter to continue or /end: ").strip()=="/end":
                        break
                    continue
                if not text:
                    console.print("No reliable transcript. Please repeat.")
                    continue
                if review or unsure:
                    correction = input(f'Heard "{text}". Enter confirms, type correction, /repeat or /end: ').strip()
                    if correction=="/end":
                        break
                    if correction=="/repeat":
                        continue
                    text = correction or text
                number += 1
                if save:
                    retain(pcm,report,number)
                if job is None or job.done():
                    ok,frame = cap.read() if cap else (False,None)
                    job = pool.submit(enrich,pcm,frame if ok else None,number)
                else:
                    report.event("WARNING","Emotion worker busy; skipped optional sample",turn=number)
                case = turn(care,case,text,report)
                playback = Playback(case["messages"][-1]["text"],report)
            if playback and case["status"]!="open":
                playback.thread.join()
        finally:
            if playback:
                playback.interrupt()
    if not number:
        return "skipped"
    return "partial" if any(e["module"] in ("ERROR","WARNING") for e in report.events) else "pass"
