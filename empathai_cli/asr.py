from difflib import SequenceMatcher
from functools import cached_property
import json
import os
import re
from time import perf_counter

from .audio import RATE, file_blocks, microphone, retain
from .report import console, elapsed, yes

SENTENCES = (
    "I have a billing issue.", "There is a building issue.",
    "I want to check my billing statement.", "The building is under construction.",
    "My payment was deducted twice.", "I want to cancel my subscription.",
)


def tokens(text):
    return re.findall(r"\w+",text.casefold())


def distance(a,b):
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev = row
    return prev[-1]


def rates(reference, text):
    a, b = tokens(reference), tokens(text)
    if not a:
        raise ValueError("WER needs a nonempty reference")
    chars = " ".join(a)
    return dict(wer=distance(a,b)/len(a), cer=distance(chars," ".join(b))/len(chars))


class ASR:
    @cached_property
    def model(self):
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        return Model(os.getenv("EMPATH_ASR_MODEL","models/vosk-model-small-en-us-0.15"))

    @cached_property
    def finalizer(self):
        from empath.live_asr import FinalTranscriber
        return FinalTranscriber()

    def recognize(self, blocks, report, second=True):
        from vosk import KaldiRecognizer
        rec = KaldiRecognizer(self.model,RATE)
        rec.SetWords(True)
        pcm = bytearray()
        words = []
        partial = ""
        start = perf_counter()
        for block in blocks:
            pcm.extend(block)
            if rec.AcceptWaveform(block):
                words.extend(json.loads(rec.Result()).get("result",[]))
            else:
                current = " ".join([*(w["word"] for w in words), json.loads(rec.PartialResult()).get("partial","")]).strip()
                if current and current != partial:
                    partial = current
                    report.event("ASR","Provisional caption",private=current)
        words.extend(json.loads(rec.FinalResult()).get("result",[]))
        stream = " ".join(w["word"] for w in words)
        report.event("AUDIO","Segment captured",seconds=len(pcm)/(2*RATE), streaming_ms=elapsed(start))
        ended = perf_counter()
        final, backend = self.finalizer.decode(pcm,words) if second else (stream,"Vosk")
        uncertain = [{w["word"]:round(w["conf"],3)} for w in words if w["conf"] < .7]
        changed = [(" ".join(tokens(stream)[i:j])," ".join(tokens(final)[k:l]))
                   for op,i,j,k,l in SequenceMatcher(None,tokens(stream),tokens(final)).get_opcodes() if op!="equal"]
        report.event("ASR","Final transcript", private=dict(last_partial=partial, vosk=stream, final=final,
                     low_confidence_words=uncertain, disagreements=changed), finalization_ms=elapsed(ended),
                     changed_spans=len(changed), uncertain_word_count=len(uncertain), backend=backend)
        return bytes(pcm), stream, final, bool(changed or uncertain or not final or backend=="Vosk fallback")


def recognition_test(report):
    console.print("Reference examples (or enter your own):")
    for i,s in enumerate(SENTENCES,1):
        console.print(f"{i}. {s}")
    engine = ASR()
    second = not input("Use second-pass recognition? [Y/n] ").lower().startswith("n")
    save = yes("Save raw test audio?")
    turn = 0
    while True:
        path = input("Audio file, Enter for microphone, or /end: ").strip()
        if path == "/end":
            return "pass" if turn else "skipped"
        ref = input("Expected transcript or example number (saved for scoring; blank skips): ").strip()
        if ref in map(str,range(1,len(SENTENCES)+1)):
            ref = SENTENCES[int(ref)-1]
        pcm, draft, final, unsure = engine.recognize(file_blocks(path) if path else microphone(),report,second)
        turn += 1
        if ref and tokens(ref):
            report.event("METRICS","Raw recognition vs reference", reference=ref, vosk_final=draft, final=final,
                         first_pass=rates(ref,draft), final_pass=rates(ref,final))
        if save:
            retain(pcm,report,turn)
        if unsure:
            answer = input("Confirm this reading (Enter), type the correction, or /repeat: ").strip()
            report.event("ASR","Review", disposition="repeat" if answer=="/repeat" else "corrected" if answer else "confirmed")
            if answer=="/repeat":
                continue
        if not yes("Test another utterance?"):
            return "pass" if final else "inconclusive"
