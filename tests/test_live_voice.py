"""Browser-in-the-loop call. Customer speech is synthesized as the conversation unfolds."""
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from urllib.request import urlopen
import wave

import cv2
from playwright.sync_api import sync_playwright

from empath.cases import CaseStore


# Inject ONLY the browser input devices. The app's worklet, VAD, transport,
# ASR, RAG, LLM, speaker scheduling, case store and enrichment are unmodified.
DEVICES = """navigator.mediaDevices.getUserMedia = async (constraints) => {
  if (window.denyMic) throw new DOMException('denied','NotAllowedError');
  if(constraints.video) {
    const canvas=document.createElement('canvas');canvas.width=320;canvas.height=240;
    const image=new Image();image.src=window.cameraImage;await image.decode();
    canvas.getContext('2d').drawImage(image,0,0,320,240);
    const stream=canvas.captureStream(1);
    window.cameraTrack=stream.getVideoTracks()[0];
    return stream;
  }
  window.customerContext = new AudioContext();
  await customerContext.resume();
  window.mic = customerContext.createMediaStreamDestination();
  window.inputCursor=0;
  return mic.stream;
};
window.feed = (data) => {
  const bytes=Uint8Array.from(atob(data), c=>c.charCodeAt(0));
  const pcm=new Int16Array(bytes.buffer);
  const buffer=customerContext.createBuffer(1,pcm.length,22050);
  const channel=buffer.getChannelData(0);
  for(let i=0;i<pcm.length;i++) channel[i]=pcm[i]/32768;
  const speech=customerContext.createBufferSource();speech.buffer=buffer;
  speech.connect(mic);inputCursor=Math.max(inputCursor,customerContext.currentTime+.06);
  speech.start(inputCursor);inputCursor+=buffer.duration;
};
window.interruptedBuffers=0;
const Socket=window.WebSocket;
window.WebSocket=class extends Socket {
  constructor(...args){super(...args);if(this.url.startsWith('ws://127.0.0.1:') && !this.url.includes('_stcore'))window.callSocket=this;}
};
const originalStop=AudioBufferSourceNode.prototype.stop;
AudioBufferSourceNode.prototype.stop=function(...args){
  if(this.context.sampleRate===16000) window.interruptedBuffers++;
  return originalStop.apply(this,args);
};
"""


def speak(page, words):
    # Stream newly synthesized customer samples into the running virtual mic.
    # No WAV fixtures, upload controls, transcript injection or canned replies.
    with subprocess.Popen(["espeak-ng","-v","en-us","-s","145","--stdout","--",words],
                          stdout=subprocess.PIPE) as proc:
        with wave.open(proc.stdout) as stream:
            while chunk := stream.readframes(2205):
                page.evaluate("s=>feed(s)", base64.b64encode(chunk).decode())


@contextmanager
def application(db):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.address","127.0.0.1",
                             "--server.port",str(port),"--server.headless","true","--server.fileWatcherType","none"],
                            env={**os.environ,"EMPATH_DB":str(db),"EMPATH_MODE":"local"},
                            stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic()+30
        while time.monotonic() < deadline:
            try:
                with urlopen(url+"/_stcore/health", timeout=1):
                    break
            except OSError:
                time.sleep(.1)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def camera_image():
    cap = cv2.VideoCapture("data/videos/customer_call.mp4")
    detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise AssertionError("No face in sample camera fixture")
            frame = cv2.resize(frame,(320,240))
            if len(detector.detectMultiScale(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),1.1,5,minSize=(30,30))):
                return "data:image/jpeg;base64,"+base64.b64encode(cv2.imencode(".jpg",frame)[1]).decode()
    finally:
        cap.release()


class LiveCallTest(unittest.TestCase):
    def test_continuous_call(self):
        with TemporaryDirectory() as tmp, application(Path(tmp)/"desk.sqlite") as url, sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", args=["--autoplay-policy=no-user-gesture-required"])
            try:
                page=browser.new_page()
                page.add_init_script(DEVICES)
                wire=[]
                def observe(ws):
                    if not ws.url.endswith("stream"):
                        def receive(frame):
                            if isinstance(frame,str):
                                msg=json.loads(frame)
                                wire.append((time.monotonic(),msg["type"],msg.get("turn"),msg.get("text","")))
                        ws.on("framereceived",receive)
                page.on("websocket",observe)
                page.goto(url)
                start=page.get_by_role("button",name="Start live call")
                start.wait_for(timeout=40000)
                page.evaluate("window.denyMic=true");start.click()
                page.get_by_text("Microphone permission denied.",exact=False).wait_for()
                self.assertTrue(page.get_by_role("textbox",name="Write a message").is_enabled())
                page.evaluate("window.denyMic=false")
                page.evaluate("v=>window.cameraImage=v",camera_image())
                page.get_by_label("Include camera cues").check()
                start.click()
                page.get_by_text("Listening. Speak whenever",exact=False).wait_for(timeout=20000)

                speak(page,"I forgot")
                page.evaluate("inputCursor += .24")  # a pause inside one turn
                speak(page,"my password")
                page.get_by_text("service.json#signin/1",exact=False).wait_for(timeout=30000)
                page.get_by_text("Speaking · interrupt",exact=False).wait_for()
                speak(page,"It still does not work")
                page.get_by_text("service.json#signin/2",exact=False).wait_for(timeout=20000)
                page.get_by_text("Speaking · interrupt",exact=False).wait_for()
                speak(page,"Actually I meant tracking my package")
                page.get_by_text("service.json#delivery/1",exact=False).wait_for(timeout=20000)
                page.get_by_text("Speaking · interrupt",exact=False).wait_for()
                speak(page,"Please cancel my order")
                page.get_by_text("Reference: DEMO-",exact=False).first.wait_for(timeout=20000)
                self.assertGreater(page.evaluate("interruptedBuffers"),0)
                page.get_by_text("Speaking · interrupt",exact=False).wait_for()
                # End call after handoff instead of waiting for the ticket ID to finish playing.
                end=page.get_by_role("button",name="End live call")
                if end.count():
                    end.click()
                self.assertEqual(page.evaluate("mic.stream.getAudioTracks()[0].readyState"),"ended")
                self.assertEqual(page.evaluate("cameraTrack.readyState"),"ended")
                store=CaseStore(Path(tmp)/"desk.sqlite")
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    case=store.list()[0]
                    if case.get("analyzed_messages")==7:
                        break
                    time.sleep(.1)
                self.assertEqual(case["ticket"]["reason"],"authorization")
                self.assertEqual(len(case["messages"]),8)
                self.assertEqual(case["analyzed_messages"],7)
                self.assertTrue(any(all(r["features"].values()) and r["gnn"] for r in case["rows"]))
                self.assertTrue(any(t=="partial" and text for _,t,_,text in wire))
                for turn in range(1,5):
                    events={kind:stamp for stamp,kind,i,_ in reversed(wire) if i==turn}
                    self.assertIn("audio", events)
                    print(f"Turn {turn}, final transcript → first audio packet: {events['audio']-events['final']:.2f}s")
                print("Live recognized turns:", [text for _,kind,_,text in wire if kind=="final"])

                page.get_by_text(f"Conversation {case['id'][:8]} · waiting",exact=True).wait_for()
                page.get_by_role("button",name="New conversation").click()
                page.get_by_text("How can I help? Ask about an invoice",exact=False).wait_for()
                start.click()
                page.get_by_text("Listening. Speak whenever",exact=False).wait_for()
                page.evaluate("callSocket.close()")
                page.get_by_text("Voice disconnected.",exact=False).wait_for()
                self.assertEqual(page.evaluate("mic.stream.getAudioTracks()[0].readyState"),"ended")
                start.click()
                page.get_by_text("Listening. Speak whenever",exact=False).wait_for()
                speak(page,"I was charged twice")
                page.get_by_text("service.json#duplicate/1",exact=False).wait_for()
                speak(page,"It still does not work")
                page.get_by_text("service.json#duplicate/2",exact=False).wait_for()
                speak(page,"It still does not work")
                page.get_by_text("Rather than repeat a step",exact=False).wait_for()
                speak(page,"Okay")
                page.get_by_text("Reference: DEMO-",exact=False).first.wait_for()
                second=next(c for c in store.list() if c["id"]!=case["id"])
                self.assertEqual(second["ticket"]["reason"],"affirm")
                self.assertEqual(second["status"],"waiting")
                self.assertEqual(len(second["steps"]),2)
                print("Reconnected billing call: two steps, handoff offer, spoken acceptance.")
            except Exception:
                print("Client state:", page.locator("body").inner_text()[-1800:])
                print("Last call events:",wire[-15:])
                print("Dialogue:", [(k, t) for _,k,_,t in wire if k in ("final","reply")])
                raise
            finally:
                browser.close()


if __name__=="__main__":
    unittest.main()
