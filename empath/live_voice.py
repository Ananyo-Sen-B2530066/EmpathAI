"""Loopback live-call transport: 16 kHz PCM in, partial text and streamed PCM out."""
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from functools import cached_property
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import subprocess
from threading import BoundedSemaphore, Event, Lock, Thread
from time import monotonic
from tempfile import TemporaryDirectory
from contextlib import contextmanager
import wave

import cv2
import numpy as np
from PIL import Image
import torch
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from .cases import Conflict
from .live_asr import FinalTranscriber

RATE = 16000
DEFAULT_CUE_WAIT = 0.4
LOG = logging.getLogger(__name__)


def speech_cue_wait():
    """Bound the wait for current-utterance speech emotion to 250–500 ms."""
    try:
        seconds = float(os.getenv("EMPATH_SPEECH_CUE_WAIT", DEFAULT_CUE_WAIT))
    except ValueError:
        return DEFAULT_CUE_WAIT
    if seconds <= 0:
        return 0.0
    return min(0.5, max(0.25, seconds))


def waveform(pcm):
    return torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32")/32768)


def ready_cue(future, wait=DEFAULT_CUE_WAIT):
    """Return the speech cue only if it is ready inside the bounded wait."""
    if future is None:
        return None
    try:
        return future.result(timeout=max(0.0, wait))
    except FutureTimeout:
        return None
    except Exception:
        LOG.exception("Optional current-utterance speech cue failed")
        return None


def resolve_speech_cue(future, recognizer, pcm):
    """Reuse a cue already queued for the reply; otherwise analyze the audio now."""
    if future is not None:
        try:
            return future.result()
        except Exception:
            LOG.exception("Optional current-utterance speech cue failed")
    return recognizer.speech(waveform(pcm))


@contextmanager
def synthesized_audio(text):
    """Use the Mac's conversational voice when available, with portable fallback."""
    if shutil.which("say"):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"response.wav"
            result = subprocess.run(["say", "-v", "Samantha", "-r", "185", "-o", str(path),
                                     "--file-format=WAVE", "--data-format=LEI16@22050", "--", text],
                                    capture_output=True)
            if result.returncode == 0 and path.is_file():
                with wave.open(str(path), "rb") as output:
                    yield output
                return
    with subprocess.Popen(["espeak-ng","-v","en-us","-s","165","--stdout","--",text],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            with wave.open(proc.stdout, "rb") as output:
                yield output
        finally:
            if proc.poll() is None:
                proc.terminate()


class VoiceService:
    def __init__(self, store, care):
        self.store, self.care = store, care
        self.transcriber = FinalTranscriber()
        self.tokens = {}
        self.lock = Lock()
        self.active = set()
        self.analysis = ThreadPoolExecutor(1, thread_name_prefix="voice-analysis")
        self.analysis_slots = BoundedSemaphore(8)
        self.server = serve(self.connect, "127.0.0.1", 0, max_size=120_000, compression=None)
        self.port = self.server.socket.getsockname()[1]
        Thread(target=self.server.serve_forever, daemon=True, name="voice-ws").start()

    def grant(self, owner, case_id):
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.tokens = {k:v for k,v in self.tokens.items() if v[0] > monotonic()}
            self.tokens[token] = (monotonic()+3600, owner, case_id)
        return token

    @cached_property
    def model(self):
        from vosk import Model, SetLogLevel
        path = Path(os.getenv("EMPATH_ASR_MODEL", "models/vosk-model-small-en-us-0.15"))
        if not (path/"am/final.mdl").is_file():
            raise ValueError("The live English recognition model is missing. See README → Live calls.")
        SetLogLevel(-1)
        return Model(str(path))

    def connect(self, ws):
        import urllib.parse
        case_id = None
        try:
            origin = urllib.parse.urlsplit(ws.request.headers.get("Origin", ""))
            if origin.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("Live calls require the local service desk.")
            hello = json.loads(ws.recv(timeout=5))
            with self.lock:
                grant = self.tokens.get(hello.get("token", ""))
                if not grant or grant[0] < monotonic():
                    raise ValueError("Call link expired. Refresh the conversation and try again.")
                _, owner, assigned = grant
                if assigned in self.active:
                    raise ValueError("A call is already active for this conversation.")
                self.active.add(assigned)
                case_id = assigned
            if self.store.get(case_id, owner)["status"] != "open":
                raise ValueError("This conversation is no longer accepting assistant calls.")
            if not (shutil.which("espeak-ng") or shutil.which("say")):
                raise ValueError("Live speech output requires espeak-ng. Text chat remains available.")
            Call(self, ws, owner, case_id).listen()
        except ConnectionClosed:
            pass
        except Exception as exc:
            if not isinstance(exc, ValueError):
                LOG.exception("Live call transport failed")
            try:
                message = str(exc) if isinstance(exc, ValueError) else "Voice connection failed. Retry or use text chat."
                ws.send(json.dumps(dict(type="error", text=message)))
            except ConnectionClosed:
                pass
        finally:
            with self.lock:
                self.active.discard(case_id)

    def speech_cue(self, pcm):
        """Run on the serialized analysis worker so speech inference never races."""
        return self.care.analyst.recognizers.speech(waveform(pcm))

    def warmup(self):
        """Load the speech model during the greeting so the first reply isn't slowed."""
        try:
            self.care.analyst.recognizers.voice
        except Exception:
            LOG.exception("Optional live speech model warmup failed")

    def enrich(self, owner, case_id, count, pcm, jpeg, start, end, speech_future=None):
        try:
            case = self.store.get(case_id, owner)
            prior = case.get("analyzed_messages", 0)
            if prior >= count:
                return
            analyst = self.care.analyst
            pending = [dict(speaker="Customer" if m["role"] == "customer" else "Agent", text=m["text"])
                       for m in case["messages"][prior:count]]
            rows = analyst.recognize(dict(rows=pending))["rows"]
            last = rows[-1]
            last["features"]["speech"] = resolve_speech_cue(
                speech_future, analyst.recognizers, pcm)
            if jpeg:
                image = Image.open(BytesIO(jpeg))
                if image.format == "JPEG" and image.width <= 640 and image.height <= 480:
                    frame = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
                    last["features"]["face"] = analyst.recognizers.face_frame(frame)
            last.update(start=start, end=end)
            context = analyst.context(dict(rows=case["rows"]+rows))
            events = analyst.evidence(context)["events"]
            self.store.save_analysis(case_id, count, dict(rows=context["rows"], events=events,
                analyzed_messages=count, analysis_note="", recommendation=analyst.recommend(
                    dict(events=events, use_llm=False))["draft"]))
        except Exception:
            LOG.exception("Optional live analysis failed")
        finally:
            self.analysis_slots.release()


class Call:
    def __init__(self, service, ws, owner, case_id):
        self.service, self.ws = service, ws
        self.owner, self.case_id = owner, case_id
        self.closed = Event()
        self.turn = 0
        self.terminal = False
        self.turn_slots = BoundedSemaphore(3)
        self.started = monotonic()

    def send(self, kind, **fields):
        self.ws.send(json.dumps(dict(type=kind, **fields)))

    def listen(self):
        from vosk import KaldiRecognizer
        model = self.service.model
        recognizer = None
        worker = ThreadPoolExecutor(1, thread_name_prefix="voice-replies")
        self.send("ready")
        if (speech_cue_wait() > 0 and self.service.care.emotion_enabled
                and not self.service.care.demo):
            self.service.analysis.submit(self.service.warmup)
        worker.submit(self.greet)
        try:
            for packet in self.ws:
                if isinstance(packet, bytes):
                    if recognizer is None or len(packet)%2 or len(pcm)+len(packet)>RATE*2*32:
                        raise ValueError("Invalid live audio segment.")
                    pcm.extend(packet)
                    if recognizer.AcceptWaveform(packet):
                        words.extend(json.loads(recognizer.Result()).get("result", []))
                    if monotonic()-last_partial > .2:
                        partial = json.loads(recognizer.PartialResult()).get("partial", "")
                        self.send("partial", turn=self.turn, text=" ".join([*(w["word"] for w in words), partial]).strip())
                        last_partial = monotonic()
                    continue
                msg = json.loads(packet)
                if msg["type"] == "status":
                    if not self.terminal and self.service.store.status(self.case_id, self.owner) != "open":
                        self.send("handoff")
                        break
                elif msg["type"] == "start" and recognizer is None:
                    self.turn += 1
                    recognizer = KaldiRecognizer(model, RATE)
                    recognizer.SetWords(True)
                    pcm, words, jpeg = bytearray(), [], None
                    start = monotonic()-self.started
                    last_partial = 0
                elif msg["type"] == "frame" and recognizer is not None:
                    jpeg = base64.b64decode(msg["jpeg"], validate=True)
                elif msg["type"] == "end" and recognizer is not None:
                    words.extend(json.loads(recognizer.FinalResult()).get("result", []))
                    recognizer = None
                    if not self.turn_slots.acquire(False):
                        raise ValueError("Speech is arriving faster than replies. Please reconnect or use text.")
                    worker.submit(self.respond, self.turn, words, bytes(pcm), jpeg, start)
                else:
                    raise ValueError("Unexpected call event.")
        finally:
            self.closed.set()
            # Release the call slot promptly even if the OS voice is still
            # preparing audio. The worker observes closed before saving or playing.
            worker.shutdown(wait=False, cancel_futures=True)

    def greet(self):
        try:
            self.speak(0, "Hi, I’m listening. How can I help?")
            if not self.closed.is_set():
                self.send("done", turn=0, status="open")
        except ConnectionClosed:
            pass

    def respond(self, turn, words, pcm, jpeg, start):
        try:
            text = self.service.transcriber.transcript(pcm, words)
            if self.closed.is_set():
                return
            self.send("final", turn=turn, text=text)
            if not text:
                if self.turn == turn:
                    self.speak(turn, "I didn't catch that. Could you say that again?")
                    self.send("done", turn=turn, status="open")
                return
            # Ask the serialized analysis worker for this utterance's speech
            # emotion, but let the reply proceed after a short bounded wait.
            speech_future = None
            cue_wait = speech_cue_wait()
            if (cue_wait > 0 and self.service.care.emotion_enabled
                    and not self.service.care.demo):
                try:
                    speech_future = self.service.analysis.submit(self.service.speech_cue, pcm)
                except RuntimeError:
                    speech_future = None
            speech_cue = ready_cue(speech_future, cue_wait) if speech_future else None
            for attempt in range(3):
                case = self.service.store.get(self.case_id, self.owner)
                if self.closed.is_set():
                    return
                if case["status"] == "resolved":
                    self.send("error", text="This case has been closed. Start a new conversation.")
                    return
                updated = self.service.care.respond(
                    case, text, defer_insights=True, speech_cue=speech_cue)
                if self.closed.is_set():
                    return
                count = len(case["messages"])+1
                try:
                    self.terminal = updated["status"] != "open"
                    case = self.service.store.save(updated)
                    break
                except Conflict:
                    self.terminal = False
                    if attempt == 2:
                        raise
            msg = case["messages"][-1]
            reply = msg["text"] if msg["role"] == "assistant" else "Your message has been sent to the representative."
            self.send("reply", turn=turn, text=reply, source=msg.get("source"), status=case["status"])
            if not self.service.care.demo and self.service.analysis_slots.acquire(False):
                self.service.analysis.submit(self.service.enrich, self.owner, self.case_id, count, pcm, jpeg,
                                             start, start+len(pcm)/(2*RATE), speech_future)
            if self.turn == turn and not self.closed.is_set():
                spoken = reply
                prefix = ((msg.get("style") or {}).get("prefix") or "").strip()
                if msg.get("action") == "answer":
                    passage = msg["source"]["passage"].replace(" → ", ", then ")
                    spoken = (prefix + " " if prefix else "") + passage + " Did that help?"
                elif msg.get("action") == "ticket":
                    spoken = "I’ve sent your conversation to human support. Your reference is in the chat."
                self.speak(turn, spoken)
            self.send("done", turn=turn, status=case["status"])
        except ConnectionClosed:
            pass
        except Exception:
            LOG.exception("Live response failed")
            if not self.closed.is_set():
                self.send("error", text="Voice reply interrupted. Refresh the chat to see any saved messages.")
        finally:
            self.turn_slots.release()

    def speak(self, turn, text):
        with synthesized_audio(text) as output:
            rate = output.getframerate()
            playback = monotonic()
            while self.turn == turn and not self.closed.is_set():
                chunk = output.readframes(rate//10)
                if not chunk:
                    break
                self.send("audio", turn=turn, rate=rate, pcm=base64.b64encode(chunk).decode())
                playback += len(chunk)/(2*rate)
                self.closed.wait(max(0., playback-monotonic()-.25))
