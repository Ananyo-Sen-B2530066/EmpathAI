"""Bundle the runnable demo and presentation using a file allowlist."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

files = """
README.md project.md REPORT.md app.py speech_demo.py environment.py .env.example
requirements.txt requirements-demo.txt requirements-publish.txt
empathai_cli/requirements.txt empath/voice_client.js
docs/architecture.png docs/speech-demo.md docs/publishing.md docs/graph-rag.md docs/demo-preparation.md
docs/graph-evaluation.json docs/terminal-tests.md docs/meld-refresh.md docs/meld-refresh.json docs/meld-balanced.json
scripts/evaluate_refresh.py scripts/cache_av.py scripts/tune_av.py scripts/verify_av.py docs/meld-av.md docs/meld-av-control.json INSTRUCTIONS.md
models/meld_av/face.safetensors models/meld_av/speech.safetensors models/meld_av/heads.json
models/meld_av/gnn.pt models/meld_av/fusion.pt models/meld_av/metrics.json models/meld_av/speech_calibration.json
scripts/export_ui.py models/meld_ui/text.safetensors models/meld_ui/gnn.pt
models/meld_ui/fusion.pt models/meld_ui/metrics.json
demo/EmpathAI.html demo/EmpathAI.zip demo/EmpathAI.mp4 demo/EmpathAI.srt
demo/EmpathAI.pptx demo/EmpathAI-slides.pdf demo/EmpathAI-report.pdf
models/research/metrics.json models/research/gnn.pt models/research/fusion.pt
models/research/speech_calibration.json models/cause_ranker.json models/train.ipynb
docs/face-models/README.md docs/face-models/model-comparison.png docs/face-models/confusion-matrix.png
docs/face-models/per-class-accuracy.png docs/face-models/sample-predictions.png
docs/face-models/training-simple-cnn.png docs/face-models/training-vgg16-pretrained.png
docs/face-models/training-vgg16-manual.png docs/face-models/training-resnet18-pretrained.png
docs/face-models/training-resnet18-manual.png
data/support_examples.json data/audio/demo_duplicate_charge.wav
scripts/demo_password.wav scripts/speech_demo.html scripts/build_speech_demo.py
scripts/capture_demo.py scripts/publish_demo.py scripts/render_walkthrough.py
scripts/package_release.py tests/graph_questions.json reports/emotion_eval.json
""".split()
for pattern in ("empath/**/*.py", "views/*.py", "empathai_cli/*.py", "tests/*.py",
                "knowledge/**/*.json", "knowledge/**/*.md"):
    files.extend(str(p) for p in sorted(Path(".").glob(pattern)))

with ZipFile("demo/EmpathAI-release.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        if Path(name).is_symlink():
            raise ValueError(name)
        archive.write(name, Path("EmpathAI")/name)
