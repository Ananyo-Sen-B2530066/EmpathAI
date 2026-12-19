# EmpathAI customer care

**[Start with the project overview](project.md)** for the problem, architecture, model comparisons, demo walkthrough, industry applications and conclusions.

EmpathAI is a local research service desk. Customers can ask a question, send a recording, work through a cited troubleshooting article, and request a representative. A human can take over the same conversation. The original multimodal review dashboard remains available under **Recording & transcript lab**.

**Watch:** [Narrated walkthrough](demo/EmpathAI.mp4) · [Captions](demo/EmpathAI.srt)  
**Present:** [PowerPoint with speaker notes](demo/EmpathAI.pptx) · [Slides as PDF](demo/EmpathAI-slides.pdf) · [Demo-day preparation and slide script](docs/demo-preparation.md)  
**Read:** [Technical report](demo/EmpathAI-report.pdf) · [Report source](REPORT.md) · [Architecture diagram](docs/architecture.png)

| Goal | Start here | What you need |
|---|---|---|
| Present without setup | Download and open `demo/EmpathAI.html` or play `demo/EmpathAI.mp4` | Browser or video player |
| Test a microphone or recording | Extract `demo/EmpathAI.zip` and follow its README | Python 3.11, FFmpeg, `requirements-demo.txt`, initial model downloads |
| Run customer chat and agent inbox | Follow **Run the full service desk** below in the full project | Python 3.11, FFmpeg, `requirements.txt`, approved knowledge files |
| Rebuild presentation materials | [Publishing instructions](docs/publishing.md) | Full project, Chrome, macOS voices and `requirements-publish.txt` |

The small demo ZIP contains the speech lab. The service desk needs the full project. MELD and ECF are required only for the corresponding research tasks. Use fictional examples and keep the servers on localhost.

**Using `EmpathAI-release.zip`?** Extract the entire archive, open the `EmpathAI` directory in a terminal and follow the installation steps below. This package includes the service desk source, synthetic audio samples, calibrated policy, default fusion and graph checkpoints, and presentation materials. It omits pretrained downloads, the Vosk directory, optional training experiments, research datasets, original video fixture and prior cases. Follow **Live calls** for the extra Vosk install. The research benchmarks and tests that depend on the original video fixture require the research workspace.

## Speech demo

See the [current audio/video pilot](docs/meld-av.md) for the tuned models. The [earlier speech baseline](docs/graph-rag.md#reproduce-the-speech-calibration-and-demo) measured 42.6% accuracy on 2,610 MELD utterances and a calibration error change from 0.563 to 0.097. The original slides and recorded presentation describe that earlier experiment.

Open [EmpathAI.html](demo/EmpathAI.html) in a browser for a self-contained walkthrough with two synthetic audio samples and six simulated policy examples. Download the file first if your viewer shows source code. Share [EmpathAI.zip](demo/EmpathAI.zip) for the offline walkthrough plus the microphone and file upload lab. [Setup and presenter instructions](docs/speech-demo.md).

From this project's configured environment: `venv/bin/python -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502`. The lab uses local models, requires no MELD files, and creates no tickets.

## Run the full service desk

**Active model:** `meld_av` combines the round 1 DistilRoBERTa checkpoint, tuned ViT and SpeechBrain emotion heads, and retrained fusion and graph models. Confirm `meld_av` in the sidebar and speech lab. If you set environment variables previously, set `EMPATH_MODELS=models/meld_av`, unset `EMPATH_SPEECH_CALIBRATION` and restart both apps. Choose `models/meld_ui` for round 1 with original media models or `models/research` for the original configuration.

Round 1 scored **61.23% text emotion accuracy** on 2,610 MELD test turns. This measures classification of benchmark transcripts. The service desk uses approved documents for advice, and emotion cues affect tone and the timing of offers. See [selection, packaging and limitations](docs/meld-refresh.md).

### First installation

The full setup was tested on Apple Silicon with Python 3.11. From the project root, check that `app.py`, `knowledge/` and `requirements.txt` are present. Install Homebrew first if `brew` is unavailable.

```sh
brew install python@3.11 ffmpeg portaudio
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m empath.graphrag.engine
```

Allow network access on first use. Public models need several GB of disk space. Keep `models/research/` for learned fusion, graph and calibration artifacts. On a new machine, create a fresh virtual environment and let SpeechBrain populate `models/speechbrain/`; its cache symlinks are machine-specific. Keep API mode disabled for a local demo.

### Start the app

From the project root on the configured Mac:

```sh
venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

Open **http://127.0.0.1:8501**. Ask “I forgot my password”, expand **Source**, then send “I am frustrated and it still does not work”. Expect the second sign-in step with an acknowledgment. Choose **Request a human**, then **Conversation inbox** to see the same case. Press Ctrl+C in the terminal to stop. To run the speech lab simultaneously, start the command above under **Speech demo** in another terminal.

If Python cannot import SpeechBrain, check `venv/bin/python -m pip show speechbrain`. Check `ffmpeg -version` and `ffprobe -version` for recording problems. Leave `HF_HUB_OFFLINE` unset until model downloads finish. The offline HTML is independent of these caches.

### Live calls

Open **Chat with support → Start live call** in Chrome on the same Mac as the app. Allow microphone access and speak normally; no recording upload or per-turn send button is needed. Headphones help keep the assistant's voice out of the microphone. Select **Include camera cues** *before* starting if you want facial analysis. **End live call** releases the devices and returns to the saved chat. Text chat and the separate recording uploader remain available.

The configured Mac has the English streaming recognizer and speech synthesizer installed. For a fresh install:

```sh
brew install espeak-ng
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -o "$TMPDIR/empath-vosk.zip"
unzip -qo "$TMPDIR/empath-vosk.zip" -d models
```

Alternatively, point `EMPATH_ASR_MODEL` to an unpacked English Vosk model. The service starts automatically on a loopback port. Live calls currently require a localhost browser; remote hosting would need an authenticated secure WebSocket endpoint and HTTPS. Vosk displays provisional captions; cached Whisper `base.en` (or `tiny.en`) checks completed speech. The original recording upload path continues to use Whisper.

For independent, browser-free model and call testing, run `python -m empathai_cli`. See [terminal setup, test menu and report guide](docs/terminal-tests.md).

**Try a conversation:** “I forgot my password.” While the assistant is speaking, interrupt with “It still does not work.” Then say “Actually, I meant tracking my package.” Watch the source change from account recovery to delivery. “Please cancel my order” hands the case to the demo human queue. Check **Conversation inbox → Supporting analysis** for timestamped speech, available facial signals, fusion and graph outputs.

The browser sends 20 ms mono audio frames during speech. It displays partial recognition, buffers short pauses and stops queued playback on new speech. A finalized utterance uses the same verified-response workflow as text. The call waits up to 400 ms by default for the current speech cue. Neutral, weak or late speech leaves the text cue intact. Confident joy can suppress a negative model cue; explicit wording takes priority. A negative speech cue can reinforce negative text. Only repeated negative turns with unresolved trouble and current agreement or explicit negative wording can accelerate a human offer. The customer must accept that offer.

The server streams synthesized PCM while the microphone remains open. A background worker reuses speech results for analysis, with one camera frame per utterance if enabled. Late results remain in case history for review. The application retains transcripts and model results, discarding live PCM and camera images. If the connection drops, refresh to see which turns were saved, then reconnect or type; the client does not replay speech automatically.

### Configuration

Optional: `cp .env.example .env`, edit it, then `set -a; source .env; set +a` **before** launching Streamlit. Restart after changing settings or KB files.

| Setting | Behavior |
|---|---|
| `EMPATH_MODE=local` | Default. Local FLAN-T5 generates a bounded, source-grounded reply; no external chat API. |
| `EMPATH_MODE=demo` | Text-first, credential-free extractive replies, memory, tickets and takeover. Skips model insights in customer chat. Recording transcription still needs Whisper. |
| `EMPATH_MODE=api` | Uses the OpenAI-compatible chat-completions URL, model and key in `.env.example`. Sends recent conversation context and retrieved guidance to that provider. Missing credentials, an unavailable endpoint or an unsupported response falls back to the cited local passage. |
| `EMPATH_KB` / `EMPATH_MODELS` | Customer-care article directory / checkpoint directory. Defaults: `knowledge` / `models/meld_av`. |
| `EMPATH_EMOTION=auto` | Default. Text and available multimodal emotion cues shape reply tone and pacing without changing service facts. `demo` mode uses explicit wording and unresolved-step pacing only; set `on` to load the text emotion model there too, or `off` to disable response-side styling. |
| `EMPATH_SPEECH_CUE_WAIT=0.4` | Maximum seconds a live reply waits for current-utterance speech emotion before falling back to the text cue. Clamped to 250–500 ms; `0` disables the wait while keeping background analysis for review. |
| `EMPATH_SPEECH_CALIBRATION` | Leave unset for the selected bundle's calibration. A custom path overrides it; `off` bypasses scaling. Speech can reinforce negative text or neutralize it on confident joy; speech alone never adds an opening or triggers an offer. Explicit wording takes priority. |
| `EMPATH_DB` | SQLite case store, default `outputs/care.sqlite`. |
| `EMPATH_AGENT_PASSWORD` | With no password, the demo inbox only shows cases belonging to the current Streamlit session. Set a password to enable a signed-in representative in a second browser session to review all cases. |

Browser refresh/reconnection may start a new customer session. **Refresh conversation** and **Refresh inbox** fetch changes without abandoning the session. **New conversation** starts a separate case. Uploaded files are decoded in a temporary directory; the case retains text, sources and numerical insights. This prototype stores case data in a local, unencrypted database. Use synthetic data for demonstrations.

## Five-minute demonstration

1. In **Chat with support**, ask “When are you open?” Expand **Source** to see the sample policy and its document reference. Reply “That answers my question.” The case moves to **Completed**.
2. Start a new conversation. Say “I need help”; then “I forgot my password.” Reply “It still does not work.” The second suggestion refers to the missing reset email rather than repeating the first step.
3. Say “No luck” and then “Yes please.” The assistant creates a **simulated** ticket with the issue, statements, guidance already given and possible context. It has no tool that modifies accounts, issues refunds or places orders.
4. Open **Conversation inbox**, choose the waiting case, inspect **Supporting analysis**, click **Take over conversation**, and send a message. Return to the customer page to see the representative’s reply. Mark it completed from the agent desk.
5. In a new case, record a message or upload `data/audio/demo_duplicate_charge.wav` and choose **Send recording**. The included file is synthetic speech asking for help with a duplicate charge. For a video example with a detectable face, use `data/videos/customer_call.mp4`; this sample is a dialogue clip, not a customer-care success case. The agent sees aligned ASR segments and available model scores.
6. Try “Can you repair my violin?” The assistant offers review without inventing instructions. Use the **Recording & transcript lab** for standalone transcript, audio and video analysis and the original MELD ablations.

## Knowledge and models

`knowledge/service.json` contains fictional demo FAQs with stable step citations. `knowledge/approved/catalog.json` lists additional customer-visible policy and troubleshooting documents. Care combines sentence-transformer embeddings in FAISS with bounded traversal of a Kùzu knowledge graph. The original TF-IDF router still supplies scoped FAQ matches. Run `venv/bin/python -m empath.graphrag.engine` to build or validate a snapshot and restart Streamlit after editing the corpus. See the [implementation and evaluation record](docs/graph-rag.md) for configuration, source permissions and measured limitations.

| Artifact | Role / loading |
|---|---|
| Pretrained ViT (`trpakov/vit-face-expression`), SpeechBrain Wav2Vec2-IEMOCAP, DistilRoBERTa (`j-hartmann/emotion-english-distilroberta-base`) | `empath/recognition.py` lazily loads the requested modalities. Missing streams have explicit presence indicators. |
| `cross-encoder/nli-deberta-v3-xsmall`, Whisper `tiny.en`, `google/flan-t5-small` | Pretrained intent, English transcription and language generation. No fine-tuning of these three in this project. |
| `models/meld_av/` | Default face and speech heads, calibration, fusion and graph models, and evaluation results. Requires the shared text layers below. |
| `models/meld_ui/` | Shared round 1 text layers and previous fusion and graph checkpoints. First use downloads the pinned public base. |
| `models/research/{fusion,gnn}.pt` | Original learned MLP and graph model available for rollback. |
| `models/care_sweep/{fusion,gnn}.pt` | New validation-selected weights; the loader reads their saved hidden size. Original checkpoints remain intact. |
| `models/cause_ranker.json` | Logistic pair ranker trained here on ECF 2.0, used to find candidate supporting turns. |
| `models/tuned_text/` | Experimental fine-tuned encoder and tokenizer. To load directly: `Recognizers("models/tuned_text")`. Do not silently substitute it for the encoder used to train existing fusion weights. |

## Structure

```text
app.py                     Streamlit navigation and session identity
views/                     Customer chat, agent inbox, original review lab
empath/care.py             Customer LangGraph and decision policy
empath/cases.py            Revision-checked SQLite case and ticket persistence
empath/knowledge.py        Document indexing, search and FAQ/step lookup
empath/replies.py          Constrained local generation and optional API client
empath/media.py, ui.py     Recording ingestion and shared Streamlit resources
empath/live_voice.py       Case-bound live ASR, TTS stream and asynchronous analysis
empath/voice_widget.py, voice_client.js   Browser microphone, camera, playback and barge-in
empath/recognition.py      Modality encoders
empath/graph.py, causes.py Conversation graph, trainable nets and evidence ranking
empath/workflow.py         Multimodal analyst and original review workflow
empath/{dataset,iemocap,finetune,train}.py   Data preparation and experiments
knowledge/                 Replaceable demo support documents
data/                      MELD, ECF, features, transcripts and sample recordings
models/                    Existing and new trained artifacts
scripts/                   Original standalone facial and speech prototypes
tests/                     Scenario benchmark and Streamlit integration test
outputs/                   Evaluation JSON, original predictions, runtime case DB
REPORT.md                  Architecture, workflow, measured results and limitations
```

## Reproduce the checks

See [MELD fine-tuning and retraining](docs/meld-refresh.md) for the full text experiment and the matched fusion and graph comparison.

Activate the full environment first. Run tests separately on memory-constrained machines. The speech benchmark requires local MELD media and annotations; the sweep requires extracted features. The browser tests also require Playwright and Chrome.

```sh
python -m tests.run_scenarios
python -m tests.evaluate_emotion
python -m unittest tests.test_interface
python -m unittest tests.test_emotion_response tests.test_billing_followup tests.test_graph_documents
python -m tests.evaluate_graph
```

Tests use temporary databases. `tests.run_scenarios` writes measured results to `outputs/care_evaluation.json`; `python -m tests.evaluate_emotion` writes the speech/text/face emotion benchmark to `reports/emotion_eval.json`. The interface test uses cached checkpoints offline: run the scenario benchmark first on a new machine. For the original text experiment run `python -m empath.finetune --dialogues 16 --epochs 3 --output models/text_replication`. For a new fusion run with that encoder, extract features to a **new** directory using `python -m empath.dataset --text-model models/text_replication --output data/replication_features --dialogues 16`, then point `empath.train --features` there and specify a new `--output`. IEMOCAP import requires a separately licensed local dataset.

For the continuous-voice browser test, install Google Chrome and `python -m pip install playwright`, then run `python -m unittest tests.test_live_voice`. It starts an isolated service desk and feeds newly synthesized speech into a continuously running browser microphone stream. It also exercises speaker scheduling, interruption, consent, camera processing, permission denial, disconnect and reconnect.
