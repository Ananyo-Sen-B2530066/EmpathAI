from concurrent.futures import Future
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from empath.care import Care
from empath.cases import CaseStore
from empath.graphrag.tone import (
    TONE_PHRASES, calibrate_speech, calibrate_text_only, derive_emotion_state,
    load_speech_calibration, plan_tone, verify_style)
from empath.live_voice import ready_cue, resolve_speech_cue, speech_cue_wait


ANGER_DISTRIBUTION = [0.55, 0.05, 0.05, 0.05, 0.30, 0.0, 0.0]
NEUTRAL_DISTRIBUTION = [0.10, 0.0, 0.0, 0.05, 0.75, 0.05, 0.05]
WEAK_DISTRIBUTION = [0.10, 0.05, 0.05, 0.05, 0.55, 0.10, 0.10]
SPEECH_ANGER = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
SPEECH_JOY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
SPEECH_NEUTRAL = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
SPEECH_SADNESS = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
SPEECH_LOW = [0.6, 0.0, 0.0, 0.2, 0.15, 0.05, 0.0]


def calibration_file(directory):
    """Write a deterministic test calibration separate from the fitted artifact."""
    path = Path(directory) / "speech_calibration.json"
    path.write_text(json.dumps({
        "temperature": 4.0,
        "threshold": 0.5,
        "conflict_threshold": 0.5,
        "supported_labels": ["anger", "joy", "neutral", "sadness"],
    }))
    return str(path)


class EmotionResponseTest(unittest.TestCase):
    def test_reliability_bins_include_exact_one(self):
        from tests.calibrate_speech import reliability
        bins = reliability([0, 4], [SPEECH_ANGER, SPEECH_ANGER])
        self.assertEqual(bins[-1]["count"], 2)
        self.assertEqual(bins[-1]["accuracy"], .5)

    def test_explicit_frustration_styles_cited_answer(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")

        case = care.respond(case, "I forgot my password")
        first = case["messages"][-1]
        self.assertEqual(first["action"], "answer")
        self.assertNotIn("style", first)
        self.assertEqual(case["emotion_state"]["label"], "neutral")

        case = care.respond(case, "I am frustrated and it still does not work")
        reply = case["messages"][-1]
        self.assertEqual(reply["action"], "answer")
        self.assertEqual(reply["source"]["ref"], "service.json#signin/2")
        self.assertIn(reply["source"]["passage"], reply["text"])
        self.assertTrue(reply["text"].startswith(tuple(TONE_PHRASES["frustration"])))
        self.assertTrue(verify_style(reply["style"], reply["text"]))
        self.assertEqual(case["emotion_state"]["label"], "frustration")
        self.assertIn("explicit", case["emotion_state"]["modalities"])

        case = care.respond(case, "I do not understand, what do you mean?")
        clarification = case["messages"][-1]
        self.assertEqual(clarification["action"], "explain")
        self.assertIn(clarification["source"]["passage"], clarification["text"])
        self.assertTrue(clarification["text"].startswith(tuple(TONE_PHRASES["confusion"])))
        self.assertEqual(case["emotion_state"]["label"], "confusion")

    def test_low_confidence_and_disagreeing_cues_stay_neutral(self):
        weak = derive_emotion_state("hello", row={"features": {"text": WEAK_DISTRIBUTION}})
        self.assertEqual(weak["label"], "neutral")
        self.assertEqual(plan_tone(weak, {})["prefix"], "")

        # A lone text classifier's confident sadness on terse "payment issue"
        # phrasing is calibrated toward neutral; strong evidence still passes.
        payment_issue = [0.048, 0.014, 0.086, 0.003, 0.069, 0.767, 0.013]
        calibrated = calibrate_text_only(payment_issue)
        conservative = derive_emotion_state(
            "I have a payment issue.", row={"features": {"text": calibrated}})
        self.assertEqual(conservative["label"], "neutral")
        strong_anger = [0.95, 0.01, 0.01, 0.0, 0.01, 0.01, 0.01]
        strong = derive_emotion_state(
            "This is not okay", row={"features": {"text": calibrate_text_only(strong_anger)}})
        self.assertEqual(strong["label"], "frustration")

    def test_text_primary_speech_neutral_does_not_veto(self):
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            state = derive_emotion_state(
                "it still does not work",
                row={"features": {"text": ANGER_DISTRIBUTION, "speech": SPEECH_NEUTRAL}})
        self.assertEqual(state["label"], "frustration")
        self.assertTrue(state["negative"])
        self.assertEqual(state["confidence"], 0.55)

    def test_true_conflict_falls_back_to_neutral(self):
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            disagree = derive_emotion_state(
                "it still does not work",
                row={"features": {"text": ANGER_DISTRIBUTION, "speech": SPEECH_JOY}})
        self.assertEqual(disagree["label"], "neutral")
        self.assertFalse(disagree["negative"])
        self.assertEqual(plan_tone(disagree, {})["prefix"], "")

    def test_speech_only_never_adds_tone_or_human_offer(self):
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            with_text = derive_emotion_state(
                "I forgot my password",
                row={"features": {"text": NEUTRAL_DISTRIBUTION, "speech": SPEECH_ANGER}},
                history=[{"consecutive_negative": 1, "negative_score": 0.7}])
            speech_only = derive_emotion_state(
                "I forgot my password",
                row={"features": {"speech": SPEECH_ANGER}},
                history=[{"consecutive_negative": 1, "negative_score": 0.7}])
            sad_only = derive_emotion_state(
                "I forgot my password",
                row={"features": {"text": NEUTRAL_DISTRIBUTION, "speech": SPEECH_SADNESS}})
            self.assertEqual(with_text["label"], "neutral")
            self.assertFalse(with_text["negative"])
            self.assertFalse(with_text["sustained_negative"])
            self.assertEqual(plan_tone(with_text, {})["prefix"], "")
            self.assertEqual(speech_only["label"], "neutral")
            self.assertFalse(speech_only["negative"])
            self.assertFalse(speech_only["sustained_negative"])
            self.assertEqual(sad_only["label"], "neutral")
            self.assertFalse(sad_only["sustained_negative"])

        care = Care(demo=True)
        care.text_emotion_distribution = lambda text: NEUTRAL_DISTRIBUTION
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(
                case, "I forgot my password", defer_insights=True,
                speech_cue=SPEECH_ANGER)
        self.assertNotIn("style", case["messages"][-1])
        self.assertEqual(case["emotion_state"]["label"], "neutral")

    def test_low_confidence_speech_does_not_reinforce_or_sustain(self):
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            state = derive_emotion_state(
                "it still does not work",
                row={"features": {"text": ANGER_DISTRIBUTION, "speech": SPEECH_LOW}},
                history=[{"consecutive_negative": 1, "negative_score": 0.6}])
        self.assertEqual(state["label"], "frustration")
        self.assertEqual(state["confidence"], 0.55)
        self.assertFalse(state["sustained_negative"])

    def test_explicit_negative_wording_overrides_speech_conflict(self):
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            state = derive_emotion_state(
                "I am frustrated and this is still broken",
                row={"features": {"text": ANGER_DISTRIBUTION, "speech": SPEECH_JOY}},
                history=[{"consecutive_negative": 1, "negative_score": 0.8}])
        self.assertEqual(state["label"], "frustration")
        self.assertTrue(state["negative"])
        self.assertTrue(state["sustained_negative"])
        self.assertIn("explicit", state["modalities"])

    def test_speech_calibration_and_safe_fallbacks(self):
        with TemporaryDirectory() as tmp:
            path = calibration_file(tmp)
            with patch.dict(os.environ, {"EMPATH_SPEECH_CALIBRATION": path}):
                raw = calibrate_speech(SPEECH_ANGER, temperature=1.0,
                                       supported=load_speech_calibration()["supported_labels"])
                calibrated = calibrate_speech(SPEECH_ANGER)
                self.assertEqual(max(range(7), key=lambda i: raw[i]),
                                 max(range(7), key=lambda i: calibrated[i]))
                self.assertAlmostEqual(sum(calibrated), 1.0, places=6)
                self.assertLess(max(calibrated), max(raw))
                for index in (1, 2, 6):
                    self.assertEqual(calibrated[index], 0.0)
            missing = str(Path(tmp) / "missing.json")
            with patch.dict(os.environ, {"EMPATH_SPEECH_CALIBRATION": missing}):
                fallback = load_speech_calibration()
                self.assertEqual(fallback["temperature"], 1.0)
                self.assertTrue(fallback["enabled"])
                state = derive_emotion_state(
                    "hello", row={"features": {"speech": SPEECH_ANGER}})
                self.assertEqual(state["label"], "neutral")
            invalid = Path(tmp) / "invalid.json"
            invalid.write_text("{not json")
            with patch.dict(os.environ, {"EMPATH_SPEECH_CALIBRATION": str(invalid)}):
                self.assertEqual(load_speech_calibration()["temperature"], 1.0)
            with patch.dict(os.environ, {"EMPATH_SPEECH_CALIBRATION": "off"}):
                self.assertFalse(load_speech_calibration()["enabled"])

    def test_sustained_negative_offers_human_without_auto_ticket(self):
        care = Care(demo=True)
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")

        case = care.respond(case, "I forgot my password")
        case = care.respond(case, "I am frustrated and it still does not work")
        self.assertEqual(case["messages"][-1]["action"], "answer")
        self.assertEqual(case["failures"], 1)
        self.assertEqual(case["emotion_state"]["label"], "frustration")
        self.assertFalse(case["emotion_state"]["sustained_negative"])
        self.assertIsNone(case["ticket"])

        case = care.respond(case, "This is ridiculous now")
        self.assertEqual(case["failures"], 1)
        self.assertTrue(case["emotion_state"]["sustained_negative"])
        self.assertEqual(case["messages"][-1]["action"], "offer")
        self.assertTrue(case["offered"])
        self.assertIsNone(case["ticket"])
        self.assertEqual(case["status"], "open")

        case = care.respond(case, "Yes please")
        self.assertEqual(case["messages"][-1]["action"], "ticket")
        self.assertEqual(case["status"], "waiting")
        self.assertIn("emotion_state", case["ticket"])
        self.assertIn("emotion_trend", case["ticket"])

    def test_deferred_voice_uses_text_cue_synchronously(self):
        care = Care(demo=True)
        care.text_emotion_distribution = lambda text: ANGER_DISTRIBUTION
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
        case = care.respond(case, "I forgot my password", defer_insights=True)
        reply = case["messages"][-1]
        self.assertEqual(reply["action"], "answer")
        self.assertEqual(reply["source"]["ref"], "service.json#signin/1")
        self.assertIn(reply["source"]["passage"], reply["text"])
        self.assertTrue(reply["text"].startswith(tuple(TONE_PHRASES["frustration"])))
        self.assertIn("text", case["emotion_state"]["modalities"])
        self.assertEqual(case["emotion_state"]["model_emotion"], "anger")

    def test_text_and_speech_agreement_styles_reply_and_allows_offer(self):
        care = Care(demo=True)
        care.text_emotion_distribution = lambda text: ANGER_DISTRIBUTION
        with TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"EMPATH_SPEECH_CALIBRATION": calibration_file(tmp)}):
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(
                case, "I forgot my password", defer_insights=True,
                speech_cue=SPEECH_ANGER)
            reply = case["messages"][-1]
            self.assertEqual(reply["action"], "answer")
            self.assertEqual(reply["source"]["ref"], "service.json#signin/1")
            self.assertIn(reply["source"]["passage"], reply["text"])
            self.assertTrue(reply["text"].startswith(tuple(TONE_PHRASES["frustration"])))
            self.assertEqual(case["emotion_state"]["label"], "frustration")
            self.assertIn("text", case["emotion_state"]["modalities"])
            self.assertIn("speech", case["emotion_state"]["modalities"])
            self.assertFalse(case["emotion_state"]["sustained_negative"])

            case = care.respond(
                case, "It still does not work", defer_insights=True,
                speech_cue=SPEECH_ANGER)
            self.assertEqual(case["messages"][-1]["action"], "offer")
            self.assertEqual(case["failures"], 1)
            self.assertTrue(case["emotion_state"]["sustained_negative"])
            self.assertTrue(case["offered"])
            self.assertIsNone(case["ticket"])

    def test_late_speech_cannot_confirm_the_next_turn(self):
        care = Care(demo=True)
        care.text_emotion_distribution = lambda _: ANGER_DISTRIBUTION
        with TemporaryDirectory() as tmp:
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(case, "I forgot my password", defer_insights=True)
            case["rows"] = [{"speaker": "Customer", "features": {"speech": SPEECH_ANGER}}]
            case = care.respond(case, "It still does not work", defer_insights=True)
        self.assertEqual(case["emotion_state"]["speech_effect"], "absent")
        self.assertEqual(case["messages"][-1]["action"], "answer")

    def test_speech_only_mean_and_explicit_positive(self):
        row = {"features": {"speech": SPEECH_ANGER}, "mean": SPEECH_ANGER}
        self.assertEqual(derive_emotion_state("hello", row=row)["label"], "neutral")
        row["features"]["text"] = ANGER_DISTRIBUTION
        self.assertEqual(derive_emotion_state("Thank you", row=row)["label"], "positive")

    def test_bounded_speech_cue_waits_then_falls_back(self):
        ready = Future()
        ready.set_result(ANGER_DISTRIBUTION)
        self.assertEqual(ready_cue(ready, 0.05), ANGER_DISTRIBUTION)

        pending = Future()
        self.assertIsNone(ready_cue(pending, 0.01))
        self.assertFalse(pending.done())
        pending.set_result(ANGER_DISTRIBUTION)
        self.assertEqual(pending.result(), ANGER_DISTRIBUTION)

        with patch.dict(os.environ, {"EMPATH_SPEECH_CUE_WAIT": "0.4"}):
            self.assertEqual(speech_cue_wait(), 0.4)
        with patch.dict(os.environ, {"EMPATH_SPEECH_CUE_WAIT": "2"}):
            self.assertEqual(speech_cue_wait(), 0.5)
        with patch.dict(os.environ, {"EMPATH_SPEECH_CUE_WAIT": "0.05"}):
            self.assertEqual(speech_cue_wait(), 0.25)
        with patch.dict(os.environ, {"EMPATH_SPEECH_CUE_WAIT": "0"}):
            self.assertEqual(speech_cue_wait(), 0.0)

        class FakeRecognizer:
            calls = 0

            def speech(self, wave):
                self.calls += 1
                return NEUTRAL_DISTRIBUTION

        recognizer = FakeRecognizer()
        pcm = b"\0\0" * 800
        reused = Future()
        reused.set_result(ANGER_DISTRIBUTION)
        self.assertEqual(resolve_speech_cue(reused, recognizer, pcm), ANGER_DISTRIBUTION)
        self.assertEqual(recognizer.calls, 0)
        self.assertEqual(resolve_speech_cue(None, recognizer, pcm), NEUTRAL_DISTRIBUTION)
        self.assertEqual(recognizer.calls, 1)

    def test_emotion_can_be_disabled(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"EMPATH_EMOTION": "off"}):
            care = Care(demo=True)
            case = CaseStore(Path(tmp)/"cases.sqlite").create("test")
            case = care.respond(case, "I forgot my password")
            case = care.respond(case, "I am frustrated and it still does not work")
            reply = case["messages"][-1]
            self.assertEqual(reply["action"], "answer")
            self.assertNotIn("style", reply)
            self.assertEqual(case["emotion_state"]["label"], "neutral")


if __name__ == "__main__":
    unittest.main()
