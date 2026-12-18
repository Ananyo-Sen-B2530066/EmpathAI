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
from empath.recognition import TEXT, runtime_text, runtime_dir


class RuntimeModelsTest(unittest.TestCase):
    @patch.dict(os.environ, EMPATH_MODELS="", HF_HUB_OFFLINE="1")
    def test_selected_bundle(self):
        directory = runtime_dir()
        self.assertEqual(directory, Path("models/meld_ui"))
        assistant = Care(demo=False).analyst
        self.assertEqual(assistant.recognizers.text_model, runtime_text())
        self.assertEqual(set(assistant.models), {"fusion", "gnn"})
        expected = json.loads(Path("docs/meld-refresh.json").read_text())["pilot"]
        self.assertEqual(json.loads((directory/"metrics.json").read_text()), expected)
        scores = assistant.recognizers.text("I forgot my password.")
        self.assertAlmostEqual(sum(scores), 1., places=5)
        from safetensors.torch import load_file
        layers = load_file(runtime_text())
        state = assistant.recognizers.language[1].state_dict()
        self.assertTrue(all(torch.equal(state[k].cpu(), v) for k,v in layers.items()))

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
            self.assertAlmostEqual(table.loc["fusion", "macro_f1"], 0.28449, places=4)
            self.assertAlmostEqual(table.loc["gnn", "macro_f1"], 0.29691, places=4)

    @patch.dict(os.environ, EMPATH_MODELS="", HF_HUB_OFFLINE="1")
    def test_speech_lab(self):
        app = AppTest.from_file(str(Path("speech_demo.py").resolve()), default_timeout=120).run()
        self.assertTrue(any("meld_ui" in c.value for c in app.caption))
        app.button[0].click().run()
        self.assertFalse(app.error or app.exception)
        self.assertEqual(len(app.metric), 3)
        self.assertIn("charged twice", app.text[0].value)
