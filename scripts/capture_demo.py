"""Capture a scripted customer session and lab run. Use an isolated demo DB."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(os.environ["EMPATH_BUILD"])
OUT.mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(viewport=dict(width=1160, height=720), device_scale_factor=1.5)
    page.set_default_timeout(90000)

    def shot(name, target=None):
        if target:
            target.evaluate("e=>e.scrollIntoView({block:'center',behavior:'instant'})")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=OUT/f"{name}.png", animations="disabled")

    def ask(message, expected):
        field = page.get_by_role("textbox", name="Write a message")
        field.fill(message)
        field.press("Enter")
        page.get_by_text(expected, exact=False).first.wait_for()
        page.get_by_role("button", name="Request a human").wait_for()

    page.goto("http://127.0.0.1:8501")
    page.get_by_text("Start live call", exact=True).wait_for()
    field = page.get_by_role("textbox", name="Write a message")
    field.fill("I forgot my password")
    shot("intro")
    ask("I forgot my password", "On the sign-in page")
    page.locator("summary").filter(has_text="Source").first.click()
    ref = page.get_by_text("service.json#signin/1", exact=False).first
    ref.wait_for()
    shot("source", ref)
    ask("I am frustrated and it still does not work", "Check your spam")
    answer = page.get_by_text("Check your spam", exact=False).first
    shot("follow", answer)
    page.get_by_role("button", name="Request a human").click()
    wait = page.get_by_text("You’re waiting", exact=False).first
    wait.wait_for()
    shot("handoff", wait)
    page.get_by_text("Conversation inbox", exact=True).first.click()
    takeover = page.get_by_role("button", name="Take over conversation")
    takeover.wait_for()
    shot("desk", takeover)
    page.goto("http://127.0.0.1:8502")
    run = page.get_by_role("button", name="Analyze recording")
    run.wait_for()
    shot("lab")
    run.click()
    details = page.get_by_text("Scores and thresholds", exact=True)
    details.wait_for()
    shot("scored", details)
    page.get_by_text("Upload", exact=True).click()
    page.locator("input[type=file]").set_input_files("scripts/demo_password.wav")
    page.get_by_text("demo_password.wav", exact=True).first.wait_for()
    run.click()
    page.get_by_text("I’m sorry this has been frustrating.", exact=False).first.wait_for()
    details.wait_for()
    shot("wording", details)
    browser.close()
