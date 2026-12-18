# EmpathAI terminal test bench

## Interface inspection (before implementation)

| Component | Existing interface and constraints |
|---|---|
| Face | `empath.recognition.Recognizers.vision` supplies the existing detector, processor and ViT. `expression([crop])` returns softmax scores in `LABELS` order. `face_frame` selects only the largest face; the bench must count detections and pass crops individually. |
| Voice emotion | `Recognizers.voice` loads the saved SpeechBrain Wav2Vec2 classifier. `Recognizers.speech` validates the waveform and maps native labels into a shared seven-slot vector. Use the loaded model's label encoder to display native names. |
| Recognition | Browser capture is 16 kHz mono, 20 ms blocks with pre-roll and silence endpointing (`empath/voice_client.js`). Vosk supplies partials and word confidence; `empath.live_asr.FinalTranscriber` checks completed PCM with cached Whisper weights. Terminal needs a native audio device adapter, not a WebSocket or browser. |
| Knowledge | `GraphKnowledge.hybrid_retrieve` calls FAISS and Kùzu; returns actual ranked refs, combined scores, entities, and cited edges. `by_ref` resolves full chunks. |
| Service | `Care.respond` invokes LangGraph, selecting local FLAN-T5, optional API, extractive fallback or dialogue policy. Verification and session updates already occur in this path. `CaseStore` can point at a temporary database. |
| TTS | `empath.live_voice.synthesized_audio(text)` yields PCM from macOS `say` or `espeak-ng`; the caller owns playback and interruption. |
| Tests and UI | `tests/evaluate_graph.py`, `tests/run_scenarios.py` and `tests/test_live_voice.py` contain labelled fixtures and real workflow checks; `app.py`, `views/`, and Streamlit caches remain independent. The existing app has no terminal menu, native mic capture, or per-test terminal report writer. |

## Run

From the repository root, activate the app's Python 3.11 environment:

```sh
source venv/bin/activate
python -m pip install -r requirements.txt -r empathai_cli/requirements.txt
python -c 'import whisper; whisper.load_model("base.en", device="cpu")'
python -m empathai_cli
```

Use the existing app setup for FFmpeg, Vosk and the Hugging Face weights. With cached models use `HF_HUB_OFFLINE=1`. macOS TTS uses `say`; Linux needs `espeak-ng`. Native input/output uses PortAudio (`brew install portaudio` if sounddevice cannot load it). Enable Terminal or your IDE under **System Settings → Privacy & Security → Microphone / Camera**, select the intended default input/output in Sound settings, and use headphones for barge-in. Option 8 lists devices without recording. Camera permission is requested before opening the device.

Option 3 accepts natural microphone speech or a file (first 30 s). Streaming Vosk drafts and the final acoustic pass are shown separately. Low-confidence Vosk words and changed spans are review prompts, not calibrated Whisper probabilities. A missing cached Whisper model leaves only the streaming decoder. Score either supplied reference text or one of the six numbered examples; never use the reference to condition the decoder. WER is token edit distance / reference tokens; CER uses normalized lowercase text including inter-word spaces. Scores can exceed one for insertion-heavy errors.

Options 5/6 maintain a temporary local case until exit or handoff. Voice waits for natural silence, supports spoken interruption of playback and Ctrl+C during listening to pause/end. Enable transcript review to edit before submitting each turn. Optional emotion work runs separately; a busy worker skips the next optional sample. The selected response engine is logged, including extractive fallback. No transaction access is involved.

Option 7 exercises real saved fixtures even if physical device checks are declined. `partial` means at least one check was skipped or unavailable. JSON and Markdown reports are under `reports/terminal_tests/<category>`; option 9 reopens them. Free-text customer conversations and live provisional captions are displayed rather than archived. Supplying a scoring reference saves the test reference and ASR hypotheses: use non-sensitive test sentences. Raw audio is saved only on affirmative opt-in; camera frames are never written. Ctrl+C releases devices and returns to the menu.

## Repeatable checks

- `python -m empathai_cli.evaluate_asr` synthesizes the six listed references with `espeak-ng` and decodes their PCM without passing the reference to either model. In the measured run, neutral Whisper `base.en` produced 6/6 normalized exact matches. A billing-biased decoding prompt had misrecognized two building examples. These are synthetic examples from one voice, not microphone accuracy estimates.
- `HF_HUB_OFFLINE=1 python -m unittest tests.test_terminal_voice` exercises the complete two-turn CLI call with generated PCM and an in-memory speaker sink: detection, provisional/final ASR, billing clarification, speech emotion, interruption signal, actual TTS bytes and a follow-up handoff. It does not validate hardware permissions, speaker acoustics, or a particular user's accent.
- The integration run passed fixture face and speech emotion inference, recorded ASR, local LLM, graph/verification/memory, invalid-audio handling and TTS synthesis. Device recording and physical playback were skipped. Use option 7 with those prompts enabled for an on-device check.
