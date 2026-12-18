"""Offline walkthrough checks using the Chrome setup from tests.test_live_voice."""
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

from playwright.sync_api import sync_playwright


class SpeechDemoTest(unittest.TestCase):
    def test_bundle_and_walkthrough(self):
        page_path = Path("demo/EmpathAI.html")
        config_path = Path("models/research/speech_calibration.json")
        with ZipFile("demo/EmpathAI.zip") as bundle:
            self.assertEqual(bundle.read("EmpathAI.html"), page_path.read_bytes())
            self.assertEqual(bundle.read(str(config_path.as_posix())), config_path.read_bytes())
            for path in bundle.namelist():
                if path not in ("EmpathAI.html", "README.md"):
                    self.assertEqual(bundle.read(path), Path(path).read_bytes())
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": 375, "height": 800}, offline=True)
            page.goto(page_path.resolve().as_uri())
            self.assertEqual(page.locator("button").count(), 8)
            for button in page.locator("#samples button").all():
                button.click()
                page.evaluate('document.querySelector("audio").play()')
                self.assertTrue(page.evaluate('document.querySelector("audio").duration > 0'))
            for name, effect, opening in [
                    ("Speech alone", "IGNORED", False), ("Agreement", "REINFORCED", True),
                    ("Neutral voice", "IGNORED", True), ("Conflict", "CONFLICT", False),
                    ("Timeout", "ABSENT", True), ("Explicit wording", "IGNORED", True)]:
                page.get_by_role("button", name=name).click()
                self.assertIn(effect, page.locator("#effect").inner_text())
                self.assertEqual(page.locator("#opening").inner_text().startswith("I’m sorry"), opening)
                self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
            result = json.loads(config_path.read_text())["test"]["raw"]
            self.assertIn(f"{result['ece']:.3f}", page.locator("footer").inner_text())
            browser.close()
