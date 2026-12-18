"""Streamlit integration test: runs against a temporary database and real local models."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class ServiceDeskTest(unittest.TestCase):
    def test_recording_handoff_and_close(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "EMPATH_DB":str(Path(tmp)/"interface.sqlite"), "EMPATH_MODE":"local",
            "EMPATH_AGENT_PASSWORD":"", "HF_HUB_OFFLINE":"1"}):
            app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=120).run()

            def click(label):
                next(b for b in app.button if b.label == label).click().run()
                self.assertFalse(app.exception or app.error)

            path = Path("data/audio/demo_duplicate_charge.wav")
            app.file_uploader[0].set_value((path.name, path.read_bytes(), "audio/wav")).run()
            click("Send recording")
            self.assertTrue(any("Billing → Invoices" in t.value for t in app.text))
            click("Request a human")
            self.assertTrue(any("DEMO-" in t.value for t in app.text))
            app.chat_input[0].set_value("I ordered the wrong item. How can I rectify that?").run()
            click("Leave queue and return to AI")
            self.assertTrue(any("item and quantity" in t.value for t in app.text))
            self.assertEqual(sum(t.value == "I ordered the wrong item. How can I rectify that?" for t in app.text), 1)
            app.chat_input[0].set_value("Okay").run()
            self.assertFalse(app.chat_input[0].disabled)
            app.chat_input[0].set_value("Hello? Can you hear me?").run()
            self.assertTrue(any("I’m here" in t.value for t in app.text))
            click("Request a human")
            app.switch_page("views/agent.py").run()
            click("Take over conversation")
            app.chat_input[0].set_value("I can review those invoice references.").run()
            app.switch_page("views/customer.py").run()
            self.assertTrue(any("I can review those invoice references." == t.value for t in app.text))
            app.chat_input[0].set_value("Here is my reference INV-456.").run()
            self.assertEqual(app.text[-1].value, "Here is my reference INV-456.")
            app.switch_page("views/agent.py").run()
            click("Mark completed")
            app.radio[0].set_value("Completed").run()
            self.assertTrue(any("marked this conversation complete" in t.value for t in app.text))
            app.switch_page("views/customer.py").run()
            self.assertTrue(app.chat_input[0].disabled)
            click("New conversation")
            self.assertFalse(app.chat_input[0].disabled)
            self.assertFalse(app.chat_message)


if __name__ == "__main__":
    unittest.main()
