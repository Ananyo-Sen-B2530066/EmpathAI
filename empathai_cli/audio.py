"""Native mono microphone adapter and playback; no browser, no permanent files."""
from collections import deque
from threading import Event, Thread
import wave

from .report import console

RATE = 16000


def microphone(on_speech=lambda: None):
    import numpy as np
    import sounddevice as sd
    sd.check_input_settings(channels=1, samplerate=RATE, dtype="int16")
    pre = deque(maxlen=20)
    active = False
    voiced = quiet = 0
    noise = .002
    with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=320) as stream:
        console.print("Listening · pause to finish · Ctrl+C for controls")
        for i in range(3000):
            frame, overflow = stream.read(320)
            if overflow:
                raise OSError("Microphone overflow; audio was dropped. Please retry.")
            frame = bytes(frame)
            x = np.frombuffer(frame, "<i2").astype("float32")/32768
            level = np.sqrt(np.mean(x*x))
            loud = level > max(.005, min(.035, 2.8*noise))
            if not active:
                pre.append(frame)
                voiced = voiced+1 if loud else 0
                if not loud:
                    noise = .96*noise + .04*level
                if voiced < 3:
                    if i >= 749:
                        raise TimeoutError("No speech detected in 15 seconds.")
                    continue
                active = True
                onset = i
                on_speech()
                yield from pre
            else:
                yield frame
            quiet = 0 if loud else quiet+1
            if quiet >= 50 or i-onset >= 1440:
                return


def file_blocks(path):
    from empath.recognition import audio
    samples = audio(path, end=30)
    if not samples.numel():
        raise ValueError("File contains no decodable audio")
    pcm = (samples.clamp(-1,1)*32767).short().numpy().tobytes()
    for i in range(0,len(pcm),640):
        yield pcm[i:i+640]


def retain(pcm, report, turn):
    path = report.path.parent/(report.path.name+f"-{turn}.wav")
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as wav:
        wav.setparams((1,2,RATE,0,"NONE","not compressed"))
        wav.writeframes(pcm)
    report.event("AUDIO","Opt-in research recording saved",file=path.name)


class Playback:
    def __init__(self, text, report):
        self.stop = Event()
        self.error = None
        def play():
            try:
                import sounddevice as sd
                from empath.live_voice import synthesized_audio
                with synthesized_audio(text) as wav:
                    if self.stop.is_set():
                        return
                    with sd.RawOutputStream(samplerate=wav.getframerate(), channels=wav.getnchannels(), dtype="int16") as out:
                        report.event("TTS","Playback started", rate=wav.getframerate())
                        while not self.stop.is_set():
                            block = wav.readframes(1024)
                            if not block:
                                break
                            out.write(block)
                        if self.stop.is_set():
                            out.abort()
            except Exception as exc:
                self.error = exc
                report.event("ERROR","TTS playback failed", error=str(exc))
        self.thread = Thread(target=play)
        self.thread.start()

    def interrupt(self):
        self.stop.set()
        self.thread.join()
