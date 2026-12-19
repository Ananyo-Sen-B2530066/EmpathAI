# EmpathAI · Speech demo

The `meld_av` lab uses the round 1 text layers, a fine-tuned SpeechBrain classifier and its fitted temperature, all included in the ZIP. Leave `EMPATH_SPEECH_CALIBRATION` unset. First use downloads the public base models. The offline HTML includes saved pilot results.

## Open the walkthrough (no installation)

Extract `EmpathAI.zip` and open `EmpathAI.html` in a modern browser. In the full project, open `demo/EmpathAI.html`. You can send the HTML file alone. Download and open it locally if a preview blocks its buttons. Audio, styling and saved model results are embedded; no internet connection, microphone or sign-in is needed.

**Two-minute presentation**

1. Press Play on **Demo Duplicate Charge**. Compare what you hear with the Whisper transcript. Compare the raw and calibrated voice scores. A high raw score can accompany a wrong prediction.
2. Select **Demo Password**. Listen for “I am frustrated.” When recognized, those words take priority over the predicted voice label.
3. Select **Speech alone**, then **Agreement**. The first case has neutral text. The second has negative text and supporting speech. Only the second adds an acknowledgment.
4. Try **Neutral voice**, **Conflict**, and **Timeout**. Neutral or unavailable speech preserves the text cue. A confident positive voice prediction suppresses the negative model cue. **Explicit wording** shows the override.

The first two results were computed on synthetic English recordings. The six scenarios use controlled scores to demonstrate the actual policy. The browser replays results; it does no inference. The displayed opening is the optional first line of a reply. No demo control transfers a call or opens a ticket.

## Test a new voice locally

Use the extracted ZIP or the full project. Open a terminal **in the folder containing `speech_demo.py`**. The lab needs Python 3.11, FFmpeg (including `ffprobe`), a writable directory, and several GB of free space. The first analysis needs internet access for public Whisper, SpeechBrain and Hugging Face model files. No API key, MELD dataset, Vosk or customer database is required.

If the project environment already works, skip installation and use `venv/bin/python` for the launch command on macOS/Linux. Otherwise:

**macOS** with Homebrew:

```sh
brew install python@3.11 ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-demo.txt
```

**Linux:** install Python 3.11, its `venv` package and FFmpeg with your distribution's package manager. Run the macOS commands starting at `python3.11 -m venv .venv`.

**Windows PowerShell:** install Python 3.11 and FFmpeg, allow symbolic links via Windows Developer Mode for SpeechBrain, and reopen PowerShell. Use these commands without activating the environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

**Launch on macOS/Linux:**

```sh
python -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

Open **http://127.0.0.1:8502** on the same computer. Select **Sample → Analyze recording** once to load models before presenting. Then select **Microphone**, allow access, record a short sentence and stop, or choose **Upload** (WAV, MP3, M4A). Press **Analyze recording** again. Try saying “I can’t sign in” twice with different delivery and compare the transcripts first. Use a single speaker for up to 20 seconds. Press Ctrl+C in the terminal to stop the lab.

The lab runs Whisper `tiny.en`, text emotion and speech emotion on the whole clip. It waits for both results to display them. The customer-care app separately limits the live wait to 400 ms by default. Only use recordings you have permission to process. The local lab removes its temporary audio file and does not write case history. Keep it on localhost.

For offline presentations, run the sample in the extracted folder while online first. SpeechBrain uses a folder-local `wav2vec2_checkpoints` cache in addition to user caches. Moving to a new folder can require a fresh download. The standalone HTML never needs those files.

**Troubleshooting:** `No module named speechbrain` means you should check `python -m pip show speechbrain` using the same interpreter as Streamlit. Check `ffmpeg -version` and `ffprobe -version` for decoding errors. Leave `HF_HUB_OFFLINE` unset until the models have downloaded. A shared `127.0.0.1` link only works for someone running their own copy. If installation is unavailable, the HTML works independently.

## Reading the results

Speech supports anger, joy, neutral and sadness. Scores describe model outputs. They cannot establish how someone feels. The benchmark uses acted MELD dialogue with seven labels; the speech model cannot predict fear, surprise or disgust. Calibration changes score magnitude while preserving ranking. The test scores do not measure transcription accuracy or real customer-call performance.
