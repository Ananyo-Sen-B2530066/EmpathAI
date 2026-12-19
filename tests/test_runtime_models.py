"""Check the deployed encoder and the pilot's downstream checkpoint pairing."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from streamlit.testing.v1 import AppTest

from empath.care import Care
from empath.recognition import TEXT, runtime_text, runtime_dir, Recognizers, audio
from empath.graphrag.tone import load_speech_calibration


class RuntimeModelsTest(unittest.TestCase):
    @patch.dict(os.environ, EMPATH_MODELS="", HF_HUB_OFFLINE="1")
    def test_selected_bundle(self):
        directory = runtime_dir()
        self.assertEqual(directory, Path("models/meld_av"))
        assistant = Care(demo=False).analyst
        self.assertEqual(assistant.recognizers.text_model, runtime_text())
        self.assertEqual(set(assistant.models), {"fusion", "gnn"})
        report = json.loads((directory/"metrics.json").read_text())
        self.assertEqual(report["split_counts"], {"train":168, "dev":168, "test":138})
        self.assertEqual(assistant.recognizers.av_dir, directory)
        scores = assistant.recognizers.text("I forgot my password.")
        self.assertAlmostEqual(sum(scores), 1., places=5)
        from safetensors.torch import load_file
        layers = load_file(runtime_text())
        state = assistant.recognizers.language[1].state_dict()
        self.assertTrue(all(torch.equal(state[k].cpu(), v) for k,v in layers.items()))

    @patch.dict(os.environ, EMPATH_MODELS="", EMPATH_SPEECH_CALIBRATION="", HF_HUB_OFFLINE="1")
    def test_active_heads_and_calibration(self):
        from safetensors.torch import load_file
        from empathai_cli.emotions import recognizers
        directory = runtime_dir()
        model = recognizers()
        self.assertEqual(model.av_dir, directory)
        for mode, head in (("face", model.vision[1].classifier), ("speech", model.voice.mods.output_mlp.w)):
            expected = load_file(str(directory/f"{mode}.safetensors"))
            for key, value in head.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), expected[key]))
        scores = model.speech(audio("data/audio/demo_duplicate_charge.wav"))
        self.assertAlmostEqual(sum(scores), 1., places=5)
        self.assertEqual([scores[i] for i in (1, 2, 6)], [0., 0., 0.])
        config = json.loads((directory/"speech_calibration.json").read_text())
        self.assertEqual(load_speech_calibration()["temperature"], config["temperature"])
        self.assertGreaterEqual(config["threshold"], 0.55)
        self.assertIsNone(model.speech(torch.zeros(16000)))
        recognizers.cache_clear()

    @patch.dict(os.environ, EMPATH_MODELS="models/meld_ui", EMPATH_SPEECH_CALIBRATION="")
    def test_text_only_refresh_rollback(self):
        assistant = Care(demo=False).analyst
        self.assertIsNone(assistant.recognizers.av_dir)
        self.assertEqual(assistant.recognizers.text_model, runtime_text())
        self.assertAlmostEqual(load_speech_calibration()["temperature"], 18.430, places=3)
        expected = json.loads(Path("docs/meld-refresh.json").read_text())["pilot"]
        self.assertEqual(json.loads((runtime_dir()/"metrics.json").read_text()), expected)

    def test_partial_media_bundle_rejected(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"heads.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                Recognizers(model_dir=tmp)

    def test_mixed_fusion_bundle_rejected(self):
        from shutil import copyfile
        from empath.workflow import Assistant
        with TemporaryDirectory() as tmp:
            for name in ("heads.json", "gnn.pt", "fusion.pt"):
                source = "meld_ui" if name == "fusion.pt" else "meld_av"
                copyfile(Path("models")/source/name, Path(tmp)/name)
            with self.assertRaisesRegex(ValueError, "fusion.pt"):
                Assistant(tmp)

    @patch.dict(os.environ, EMPATH_MODELS="models/research")
    def test_original_bundle(self):
        self.assertEqual(runtime_text(), TEXT)
        self.assertEqual(Care(demo=False).analyst.recognizers.text_model, TEXT)

    def test_review_shows_active_metrics(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "EMPATH_MODELS": "", "EMPATH_AGENT_PASSWORD": "",
                "EMPATH_DB": str(Path(tmp)/"review.sqlite")}):
            app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
            app.switch_page("views/review.py").run()
            self.assertFalse(app.exception or app.error)
            table = app.dataframe[0].value
            expected = json.loads((runtime_dir()/"metrics.json").read_text())["matched_subset"]
            for name in ("face", "speech", "fusion", "gnn"):
                self.assertAlmostEqual(table.loc[name, "macro_f1"], expected[name]["macro_f1"])
            app.checkbox[0].uncheck()
            next(b for b in app.button if b.label == "Analyze").click().run(timeout=120)
            self.assertFalse(app.exception or app.error)
            self.assertIn("gnn", app.dataframe[2].value.columns)

    @patch.dict(os.environ, EMPATH_MODELS="", HF_HUB_OFFLINE="1")
    def test_speech_lab(self):
        app = AppTest.from_file(str(Path("speech_demo.py").resolve()), default_timeout=120).run()
        self.assertTrue(any("meld_av" in c.value for c in app.caption))
        app.button[0].click().run()
        self.assertFalse(app.error or app.exception)
        self.assertEqual(len(app.metric), 3)
        self.assertIn("charged twice", app.text[0].value)
