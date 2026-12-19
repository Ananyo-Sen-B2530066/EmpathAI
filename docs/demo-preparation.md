# Demo preparation and presentation script

Use `demo/EmpathAI.pptx` (notes are on every slide) or `demo/EmpathAI-slides.pdf` for the talk. Keep two fallbacks ready: `demo/EmpathAI.mp4` and `demo/EmpathAI.html`. The live app is a bonus, not a requirement.

## 1. Do this the day before

1. Activate the project and confirm the basics: `venv/bin/python -c "import streamlit, speechbrain, torch; print('ok')"` and `ffmpeg -version`.
2. Warm the model caches once with internet on (Whisper, SpeechBrain, MiniLM, FLAN-T5, DistilRoBERTa). The first request is slow; after that local inference is warm.
3. Run a full rehearsal with a throwaway database, so no earlier case confuses you:
   ```sh
   EMPATH_DB="$TMPDIR/empath-demo.sqlite" venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
   ```
   Remove the file and repeat once with the same command to confirm repeatability.
4. Open `demo/EmpathAI.html` in a browser and play both audio samples so the offline fallback is cached.
5. Confirm `demo/EmpathAI.pptx` opens with notes in Presenter View, or use `demo/EmpathAI-slides.pdf`.
6. Check audio output and screen mirroring. Put the two browser tabs and the PDF side by side and test Alt-Tab between them.

## 2. Fifteen minutes before

Open three terminals in the project root.

**Terminal 1 — customer care, clean database:**

```sh
EMPATH_DB="$TMPDIR/empath-demo.sqlite" venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

**Terminal 2 — speech lab:**

```sh
venv/bin/python -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

**Terminal 3 — fallbacks** (leave the tab open):

```sh
open demo/EmpathAI.html
```

**Tabs to keep open:** `http://127.0.0.1:8501` (customer care), `http://127.0.0.1:8502` (speech lab), the slide PDF and `demo/EmpathAI.html`. Open Chrome for a live call only if you plan to use the microphone.

**If a terminal fails:** check that nothing else is using the port, confirm you are in the project root, and use `venv/bin/python`, not system Python. If models are missing, the offline HTML and video still work.

## 3. Slide script (about 9 minutes)

| # | Slide | Say this (one or two sentences) | Time |
|---|---|---|---|
| 1 | EmpathAI cover | “We built a service desk that remembers what the customer already tried, keeps its sources, and hands the case to a human without starting over. The question we answer: how should support respond when a customer is frustrated?” | 20 s |
| 2 | What past work told us | “Nine papers on emotion in conversation set four rules: model the whole conversation, treat voice as fragile, judge with macro-F1, and never claim a cause or change policy.” | 50 s |
| 3 | How does a question become an answer? | “Speech becomes text; typed messages skip that step. The workflow finds approved guidance, reads the customer’s tone and history, and replies with a citation. A human can take over and the assistant stops.” | 50 s |
| 4 | “I’m frustrated. I still can’t sign in.” | “The first answer was the reset email. On the follow-up, the help article decides the next step — check spam and confirm the email — and the customer’s own words choose the opening.” | 45 s |
| 5 | Did fine-tuning help the text model? | “Round 1 improved accuracy, mostly on neutral examples. In round 2 we gave rare emotions more weight. The highlighted checkpoint scored highest on validation macro-F1, which gives all seven emotions equal weight.” | 40 s |
| 6 | What changed when we retrained the models? | “Here we compare only the 135 turns with all three signals. The original combined model predicted neutral 134 times. The live demo uses round 1 with its matching fusion and graph models. Look for meld_ui in the sidebar.” | 40 s |
| 7 | Does the backbone matter? | “This separate study has nine face classes. Pretrained ResNet18 led the custom version by 2.87 validation points. Both VGG16 variants peaked in the first epoch. The logs do not explain why.” | 45 s |
| 8 | Can we trust a confident voice prediction? | “On 2,610 MELD clips, calibration cut the confidence gap from 0.563 to 0.097. Accuracy stayed at 42.6%, below the 48.1% you would get by always saying neutral. That is why the customer’s words lead and voice can only support or soften.” | 45 s |
| 9 | Does the assistant remember what failed? | “Live demo: send ‘I forgot my password’, open the source, then say ‘I am frustrated and it still does not work’. Get a brief apology and the second step, cited.” | 30 s |
| 10 | What if the voice sounds angry? | “Play the synthetic duplicate-charge clip. Raw anger reads 100%; calibrated it is 52.4%; the words are neutral, so no apology is added.” | 30 s |
| 11 | What does the human agent receive? | “Request a human. The inbox shows the previous steps, ticket and sources; the agent takes over and replies. The assistant has no tools to move money or change accounts.” | 30 s |
| 12 | What the checks establish | “The service desk passed eight scripted scenarios, including handoff. We measured retrieval and call timing separately. The last two cards show classification experiments on different datasets. We still need independent tests with customers.” | 45 s |
| 13 | Try it yourself | “The offline HTML replays everything in a browser with no install. The lab and service desk run locally; the README has the three commands.” | 20 s |

If the slot is shorter, drop slides 5–7 and keep 2, 3, 8 and 12.

## 4. Live demo sequence (only if the room and laptop allow it)

**A. Customer care — `http://127.0.0.1:8501`**

1. In **Chat with support**, send `I forgot my password`. Expand **Source** and point at `service.json#signin/1`.
2. Send `I am frustrated and it still does not work`. Expect an acknowledgment and the second step (check spam, confirm the email), citing `service.json#signin/2`.
3. Click **Request a human**. The assistant pauses; the case enters the simulated queue.
4. Open **Conversation inbox** in the sidebar. Select the waiting case, expand **Supporting analysis**, click **Take over conversation**, send a short reply, then return to the customer tab to show it arrived.

**B. Speech lab — `http://127.0.0.1:8502`**

1. Choose the sample **Demo Duplicate Charge**, press **Analyze recording**. Read the raw speech, calibrated speech and adjusted text scores aloud. The slide deck and video show the earlier `meld_ui` experiment. The current `meld_av` lab uses [updated weights and calibration](meld-av.md).
2. Choose **Demo Password**, analyze. Whisper heard “side into” instead of “sign in” but captured “I am frustrated”; the explicit wording drives the acknowledgment even though the voice is neutral. This is the honesty moment of the demo — show the transcript error.
3. Optional: open **Microphone**, say “I can't sign in” twice with different tone, and compare transcripts before scores. Use headphones so the assistant voice is not picked up. If the browser denies the microphone, skip — do not debug in front of the room.

**C. Fallback**

- Open `demo/EmpathAI.html` for the two synthetic samples and six policy scenarios with no Python at all.
- Play `demo/EmpathAI.mp4` (captions embedded) if the laptop is slow.
- The slides PDF never needs a network connection.

## 5. Questions to expect

| Question | Answer |
|---|---|
| “42.6% is below chance, isn’t it?” | Always guessing neutral scores 48.1%. We report it and design around it: calibration makes confidence realistic, and the reply policy treats speech as a weak cue. |
| “Why did the combined model score worst on macro-F1?” | It collapsed to the majority class — 134 of 135 predictions were neutral, with zero correct non-neutral examples. |
| “Who validated this besides you?” | No one yet. The 8 scenarios, 16 routing turns and 10 retrieval questions are authored acceptance checks. Independent raters and real calls are the next step. |
| “Is the ticket real? Does it refund?” | No. The queue is a simulated local SQLite inbox; the assistant has no account, payment or order tools. |
| “Why did VGG16 stall?” | Both runs trained for six epochs and stayed near 22%. Inspect predicted class counts and gradients before drawing a conclusion. |
| “Are the two face datasets comparable?” | No. The 9-class face study is separate from MELD’s 7 labels and contributes to no EmpathAI metric. |
| “What about privacy?” | Live PCM and camera frames are discarded after processing; transcripts and results stay in a local unencrypted SQLite file. API mode is off by default. Use fictional data. |
| “Does it install fresh on Windows or Linux?” | Not tested. Only macOS on this machine was verified; caches also make the first-run path slower. |

## 6. One-line recovery plan

If a live step loads slowly, say “while that warms up, here is the recorded result”, switch to the PDF slide or HTML, and keep talking. Never wait in silence and never restart servers mid-talk.
