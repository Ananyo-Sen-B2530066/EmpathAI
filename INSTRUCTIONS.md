# EmpathAI — Step-by-Step Run Instructions

This guide explains how to install and run EmpathAI on **macOS, Linux, and Windows**.

> **Platform note:** The project's automated tests and live demo have been verified on macOS (Apple Silicon, Python 3.11). Linux and Windows setup steps are included below, but those platforms have not been verified by this project's test suite. If a platform-specific package (such as PortAudio or FFmpeg) is missing, install it with that system's package manager.

All commands assume you are in the **project root** — the folder containing `app.py`, `speech_demo.py`, and `requirements.txt`. Replace `/path/to/EmpathAI` or `C:\path\to\EmpathAI` with your actual folder path.

---

## 1. What you need

- Python **3.11**
- **FFmpeg** (required for recording uploads and audio/video processing)
- **PortAudio** (required by the audio stack; on Windows it is usually bundled with the Python `sounddevice` wheel)
- Internet access **on first run** to download public pretrained models
- Google Chrome (only needed for the optional live microphone/camera call)
- Optional: **eSpeak NG** for spoken assistant output on Linux/Windows (macOS uses its built-in `say` voice)

---

## 2. One-time setup

Skip this section if the `venv/` folder already exists and the project runs on your machine.

### macOS (Homebrew)

```sh
brew install python@3.11 ffmpeg portaudio
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m empath.graphrag.engine
```

### Linux — Ubuntu / Debian

```sh
sudo apt update
sudo apt install -y python3.11 python3.11-venv ffmpeg portaudio19-dev libsndfile1
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m empath.graphrag.engine
```

If `python3.11` is not available in your Ubuntu version's repositories:

```sh
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv
```

### Linux — Fedora

```sh
sudo dnf install -y python3.11 ffmpeg portaudio-devel
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m empath.graphrag.engine
```

If `ffmpeg` is not available from your configured Fedora repositories, enable RPM Fusion or install `ffmpeg-free`; verify with `ffmpeg -version`.

### Windows — PowerShell

```powershell
winget install -e --id Python.Python.3.11
winget install -e --id Gyan.FFmpeg
```

Close and reopen PowerShell so the `PATH` updates. Then, in the project root:

```powershell
cd C:\path\to\EmpathAI
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m empath.graphrag.engine
```

If PowerShell blocks script activation, temporarily allow it for this terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Or skip activation and call the virtual-environment Python directly:

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -m empath.graphrag.engine
```

### Windows — Command Prompt

```bat
cd C:\path\to\EmpathAI
py -3.11 -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m empath.graphrag.engine
```

### Common setup notes

- `python -m empath.graphrag.engine` builds or validates the local graph index. Run it once after installation and again only after editing files in `knowledge/`.
- **First run needs internet** so public models can be downloaded and cached. Before the final presentation, run the app once online and analyze one sample so the models are warm.
- On a fresh machine, SpeechBrain may recreate its cache under `models/speechbrain/`.
- Do not use `HF_HUB_OFFLINE=1` until all model downloads have completed at least once.

---

## 3. Start the demo — open three terminals

All three terminals must start in the project root. For each terminal choose the block for your operating system.

### Terminal 1 — Customer care service desk (port 8501)

**macOS / Linux (bash or zsh):**

```sh
cd /path/to/EmpathAI
rm -f "${TMPDIR:-/tmp}/empath-demo.sqlite"*
EMPATH_DB="${TMPDIR:-/tmp}/empath-demo.sqlite" venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

On macOS `$TMPDIR` is already set, so this is equivalent to the original command:

```sh
rm -f "$TMPDIR/empath-demo.sqlite"*
EMPATH_DB="$TMPDIR/empath-demo.sqlite" venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

The `rm -f` line clears old demo cases so the final presentation starts with an empty inbox. Wait until the terminal prints:

```text
URL: http://127.0.0.1:8501
```

**Windows — PowerShell:**

```powershell
cd C:\path\to\EmpathAI
Remove-Item "$env:TEMP\empath-demo.sqlite*" -ErrorAction SilentlyContinue
$env:EMPATH_DB = "$env:TEMP\empath-demo.sqlite"
.\venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

**Windows — Command Prompt:**

```bat
cd C:\path\to\EmpathAI
del /q "%TEMP%\empath-demo.sqlite*" 2>nul
set "EMPATH_DB=%TEMP%\empath-demo.sqlite"
venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

---

### Terminal 2 — Speech lab (port 8502)

**macOS / Linux (bash or zsh):**

```sh
cd /path/to/EmpathAI
venv/bin/python -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

**Windows — PowerShell:**

```powershell
cd C:\path\to\EmpathAI
.\venv\Scripts\python.exe -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

**Windows — Command Prompt:**

```bat
cd C:\path\to\EmpathAI
venv\Scripts\python.exe -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

Wait until the terminal prints:

```text
URL: http://127.0.0.1:8502
```

---

### Terminal 3 — Offline fallback and presentation files

Open the self-contained fallback page:

**macOS:**

```sh
cd /path/to/EmpathAI
open demo/EmpathAI.html
```

**Linux:**

```sh
cd /path/to/EmpathAI
xdg-open demo/EmpathAI.html
```

**Windows — PowerShell:**

```powershell
cd C:\path\to\EmpathAI
Start-Process .\demo\EmpathAI.html
```

**Windows — Command Prompt:**

```bat
cd C:\path\to\EmpathAI
start "" "demo\EmpathAI.html"
```

Also have these ready before the talk:

- `demo/EmpathAI.pptx` (with speaker notes) **or** `demo/EmpathAI-slides.pdf`
- `demo/EmpathAI.mp4` (recorded walkthrough fallback)

---

## 4. Verify the apps are running

Open in Chrome:

- **Customer care:** http://127.0.0.1:8501
- **Speech lab:** http://127.0.0.1:8502

Confirm the service desk sidebar shows the active model as **`meld_av`**.

Optional health check on macOS / Linux:

```sh
curl -fsS http://127.0.0.1:8501/_stcore/health && echo
curl -fsS http://127.0.0.1:8502/_stcore/health && echo
```

PowerShell:

```powershell
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health | Select-Object -ExpandProperty Content
Invoke-WebRequest http://127.0.0.1:8502/_stcore/health | Select-Object -ExpandProperty Content
```

Both should return `ok`. The first page load can take several seconds while models warm up.

---

## 5. What to show during the presentation

### A. Customer care demo (`http://127.0.0.1:8501`)

1. In **Chat with support**, send:
   > `I forgot my password`

2. Expand **Source** and point to `service.json#signin/1`.

3. Send:
   > `I am frustrated and it still does not work`

   Expected: an acknowledgment plus the second sign-in step citing `service.json#signin/2`.

4. Click **Request a human**.

5. Open **Conversation inbox** in the sidebar, select the waiting case, expand **Supporting analysis**, click **Take over conversation**, send a short reply, then return to the customer tab to show the reply arrived.

Optional second scenario (payment flow):

> `I have an issue with the payment.`  
> `a payment that didn't go through.`  
> `I can see that the bank has charged.`  
> `unpaid`  
> `posted`

Expected: billing intake → failed-payment check → order status → payment discrepancy answer → human ticket.

### B. Speech lab demo (`http://127.0.0.1:8502`)

1. Choose **Demo Duplicate Charge**, press **Analyze recording**.
2. Read the three scores:
   - Raw speech: anger, 100.0% rounded
   - Calibrated speech: anger, 62.6%
   - Adjusted text: neutral, 59.0%

   Point out that no extra emotional opening is added.

3. Choose **Demo Password**, analyze. Mention that Whisper transcribed “side into” instead of “sign in” but captured “I am frustrated”; the explicit wording drives the acknowledgment.

4. Optional: use the **Microphone** tab. Use headphones so the assistant voice is not captured.

### C. Optional live call (Chrome, same machine, localhost)

1. In **Chat with support**, select **Start live call**.
2. Allow microphone access and speak normally; no per-turn send button is needed.
3. Select **Include camera cues** before starting only if you want facial analysis.
4. Click **End live call** to release the microphone and camera.

Live calls require:
- Chrome on `http://127.0.0.1:8501`
- The Vosk English model at `models/vosk-model-small-en-us-0.15`
- A speech output engine: macOS `say` or **eSpeak NG** on Linux/Windows. If neither is available, use text chat instead.

To install the optional Vosk model if it is missing:

**macOS / Linux:**

```sh
cd /path/to/EmpathAI
mkdir -p models
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -o "${TMPDIR:-/tmp}/empath-vosk.zip"
unzip -qo "${TMPDIR:-/tmp}/empath-vosk.zip" -d models
```

**Windows — PowerShell:**

```powershell
cd C:\path\to\EmpathAI
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -OutFile "$env:TEMP\empath-vosk.zip"
Expand-Archive -Path "$env:TEMP\empath-vosk.zip" -DestinationPath models -Force
```

On Linux/Windows, install **eSpeak NG** from your package manager or the eSpeak NG releases page so the assistant can speak:

```sh
# Ubuntu / Debian
sudo apt install -y espeak-ng
# macOS (optional — macOS already has "say")
brew install espeak-ng
```

---

## 6. Optional checks before the final demo

Run these **before** starting the demo servers, not during the presentation, and run them separately on memory-constrained machines.

**macOS / Linux:**

```sh
cd /path/to/EmpathAI
HF_HUB_OFFLINE=1 venv/bin/python -m unittest tests.test_interface
HF_HUB_OFFLINE=1 venv/bin/python -m unittest tests.test_billing_followup
HF_HUB_OFFLINE=1 venv/bin/python -m unittest tests.test_conversation_context
HF_HUB_OFFLINE=1 venv/bin/python -m unittest tests.test_resolution_wording
venv/bin/python -m tests.run_scenarios
venv/bin/python -m tests.evaluate_graph
```

**Windows — PowerShell:**

```powershell
cd C:\path\to\EmpathAI
$env:HF_HUB_OFFLINE = "1"
.\venv\Scripts\python.exe -m unittest tests.test_interface
.\venv\Scripts\python.exe -m unittest tests.test_billing_followup
.\venv\Scripts\python.exe -m unittest tests.test_conversation_context
.\venv\Scripts\python.exe -m unittest tests.test_resolution_wording
Remove-Item Env:HF_HUB_OFFLINE
.\venv\Scripts\python.exe -m tests.run_scenarios
.\venv\Scripts\python.exe -m tests.evaluate_graph
```

Notes:

- Run without setting `EMPATH_EMOTION=off` if you want the full emotion test module (`tests.test_emotion_response`) to work.
- The test suite uses temporary databases.
- `HF_HUB_OFFLINE=1` requires that model caches were warmed earlier.

---

## 7. Stop the demo servers

Press `Ctrl+C` in Terminal 1 and Terminal 2.

If a background process still holds a port:

**macOS:**

```sh
lsof -ti tcp:8501 | xargs kill
lsof -ti tcp:8502 | xargs kill
```

**Linux:**

```sh
fuser -k 8501/tcp
fuser -k 8502/tcp
```

(Or use `lsof -ti tcp:8501 | xargs kill` if `lsof` is installed.)

**Windows — PowerShell:**

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess |
  ForEach-Object { Stop-Process -Id $_ -Force }

Get-NetTCPConnection -LocalPort 8502 -State Listen -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess |
  ForEach-Object { Stop-Process -Id $_ -Force }
```

**Windows — Command Prompt:**

```bat
netstat -ano | findstr :8501
taskkill /PID <PID_FROM_ABOVE> /F
```

---

## 8. Fallback if something fails

If a server is slow, a port is busy, or the presentation laptop struggles:

1. Say: “While that warms up, here is the recorded result.”
2. Switch to one of these:
   - `demo/EmpathAI.html` — offline interactive walkthrough, no Python needed
   - `demo/EmpathAI.mp4` — recorded narrated walkthrough
   - `demo/EmpathAI-slides.pdf` — slides, no network needed
3. Do not restart servers in the middle of the talk unless totally stuck.

Quick checks when a terminal fails:

- Make sure you are in the project root containing `app.py`.
- Use the project Python (`venv/bin/python` on macOS/Linux or `venv\Scripts\python.exe` on Windows), not system Python.
- Check that nothing else is listening on ports `8501` and `8502`.
- Verify the environment loads:

  **macOS / Linux:** `venv/bin/python -c "import streamlit, speechbrain, torch; print('ok')"`

  **Windows PowerShell:** `.\venv\Scripts\python.exe -c "import streamlit, speechbrain, torch; print('ok')"`

- Check FFmpeg is installed: `ffmpeg -version`
- If Python cannot import SpeechBrain: `python -m pip show speechbrain`
- Model/cache problems: connect to the internet, rerun the app once so missing model files can download, then retry offline. The offline HTML and video still work without any Python setup.

---

## 9. Important limitations

- **Tested platform:** macOS (Apple Silicon, Python 3.11). Linux and Windows have not been verified by the project's automated tests.
- **Browser:** live microphone/camera calls require Chrome on localhost. Text chat and recording upload remain available in other setups.
- **First run:** model downloads need network access and several GB of disk space.
- **Data:** use fictional/synthetic examples. The case database is a local, unencrypted SQLite file; the human handoff is simulated and the assistant cannot change accounts, payments, or orders.
- **Active model:** the demo defaults to `models/meld_av`. Leave `EMPATH_SPEECH_CALIBRATION` unset. To reproduce the previous text refresh, set `EMPATH_MODELS=models/meld_ui`; for the original configuration, use `EMPATH_MODELS=models/research`. Restart after changing settings.
