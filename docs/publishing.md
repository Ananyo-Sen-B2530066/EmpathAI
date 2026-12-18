# Rebuild the presentation materials

The finished files are in `demo/`. For a presentation, use the MP4 with its visible captions or the PPTX with speaker notes. The separate SRT is for editing or accessibility. The PDF slide copy preserves the layout without PowerPoint.

The publishing scripts target macOS with Chrome, Samantha (`say`), Arial, FFmpeg with libx264 and the configured project environment. Use the full project and its fitted calibration file. The scripts overwrite published outputs. Stop other servers on ports 8501 and 8502 first. Never capture a real inbox.

1. In the project root run `source venv/bin/activate` and `python -m pip install -r requirements-publish.txt`. Keep the regular application dependencies installed.
2. Start the service desk in terminal one with a temporary case database:

```sh
EMPATH_MODE=local EMPATH_AGENT_PASSWORD='' EMPATH_DB="$(mktemp -d)/case.sqlite" venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
```

3. In terminal two start the lab:

```sh
venv/bin/python -m streamlit run speech_demo.py --server.address 127.0.0.1 --server.port 8502 --server.fileWatcherType none
```

4. In terminal three, from the same root:

```sh
source venv/bin/activate
export EMPATH_BUILD="$(mktemp -d)"
python -m scripts.build_speech_demo
python -m unittest tests.test_speech_demo
python -m scripts.capture_demo
python -m scripts.publish_demo
python -m scripts.render_walkthrough
ffprobe -v error -show_entries stream=codec_name,width,height:format=duration demo/EmpathAI.mp4
```

The video uses narrated screen captures from a scripted run, with processing pauses removed. The two caller clips are synthetic. Check the resulting screen text and highlights against the narration if models, voices or layout have changed. The PDF report uses `REPORT.md` and replaces the Mermaid blocks with the architecture figure and prose. Close both servers with Ctrl+C when finished.
