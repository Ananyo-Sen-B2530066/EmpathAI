"""Repeatable acoustic contrast test (one synthetic voice; no user recordings)."""
import subprocess
from .asr import ASR, SENTENCES, rates, tokens
from .report import Report


def main():
    report = Report("speech_recognition")
    engine = ASR()
    errors = 0
    try:
        for ref in SENTENCES:
            wav = subprocess.check_output(["espeak-ng","-v","en-us","-s","145","--stdout",ref])
            pcm = subprocess.check_output(["ffmpeg","-loglevel","error","-i","pipe:0","-ar","16000",
                                           "-ac","1","-f","s16le","pipe:1"],input=wav)
            pcm = bytes(8000)+pcm+bytes(32000)
            _,draft,final,_ = engine.recognize((pcm[i:i+640] for i in range(0,len(pcm),640)),report)
            errors += tokens(final)!=tokens(ref)
            report.event("METRICS","Paired acoustic example",reference=ref,vosk_final=draft,final=final,
                         first_pass=rates(ref,draft),final_pass=rates(ref,final))
    except Exception as exc:
        report.event("ERROR","Benchmark failed",error=str(exc))
        report.save("fail")
        raise
    report.event("SUMMARY","Exact-match sentence count",correct=len(SENTENCES)-errors,total=len(SENTENCES))
    report.save("measured")


if __name__=="__main__":
    main()
