"""Terminal voice path with native device boundaries replaced by PCM source/sink."""
from contextlib import nullcontext
from threading import Event
import subprocess
import unittest
from unittest.mock import patch

from empathai_cli.report import Report
from empathai_cli.voice import voice_test


class TerminalCallTest(unittest.TestCase):
    def test_voice_turns(self):
        playing = Event()
        output = []
        phrases = iter(["Billing issue.", "Please cancel my order."])

        class Input:
            def __init__(self):
                phrase = next(phrases)
                if phrase.startswith("Please"):
                    if not playing.wait(15):
                        raise AssertionError("First reply did not start playback")
                wav = subprocess.check_output(["espeak-ng","-s","145","-v","en-us","--stdout",phrase])
                pcm = subprocess.check_output(["ffmpeg","-loglevel","error","-i","pipe:0","-ar","16000",
                                              "-f","s16le","pipe:1"],input=wav)
                self.data = iter(bytes(8000)+pcm+bytes(32000))

            def read(self,frames):
                return bytes(next(self.data,0) for _ in range(frames*2)),False

        class Output:
            def write(self,block):
                output.append(len(block))
                playing.set()

            def abort(self):
                pass

        def answer(prompt):
            if prompt.startswith("Open microphone"):
                return "y"
            if prompt.startswith("Heard "):
                return ""
            return "n"

        report = Report("customer_care")
        with patch("builtins.input",side_effect=answer), patch("sounddevice.check_input_settings"), \
             patch("sounddevice.RawInputStream",side_effect=lambda **kwargs:nullcontext(Input())), \
             patch("sounddevice.RawOutputStream",side_effect=lambda **kwargs:nullcontext(Output())):
            self.assertIn(voice_test(report),("pass","partial"))
        actions = [e["action"] for e in report.events if e["module"]=="CARE"]
        self.assertEqual(actions,["ask_billing","ticket"])
        self.assertTrue(any(e["module"]=="SPEECH_MODEL" and "label" in e for e in report.events))
        self.assertEqual(sum(e["module"]=="TTS" for e in report.events),2)
        self.assertGreater(sum(output),0)
