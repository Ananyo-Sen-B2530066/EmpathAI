# MELD audio and video pilot

The default `models/meld_av` bundle uses the [round 1 text layers](meld-refresh.md) in `models/meld_ui/text.safetensors`. The ViT face classifier and SpeechBrain wav2vec2 speech classifier were initialized from their pretrained weights and fine-tuned on frozen 768-dimensional embeddings. Whisper and Vosk still handle transcription. The separate nine-class image experiment in `models/train.ipynb` is outside this pilot.

## Data and selection

Dialogue ranges below refer to zero-based positions in each local MELD split, in annotation order. Endpoints are exclusive.

| Use | Split and range | Procedure |
|---|---|---|
| Media head training | train [16, 80) | 623 turns; 609 with detected faces; 508 with supported speech labels |
| Media head selection | dev [16, 32) | Highest seven-class macro-F1 per head on 194 face and 200 speech examples, including unsupported labels in evaluation |
| Fusion and GNN training | train [0, 16) | 168 turns, inverse-frequency class weights |
| Temperature fit and downstream selection | dev [0, 16) | 168 turns; fit speech temperature on supported labels only |
| Exploratory comparison | test [0, 16) | 138 turns; compare models on turns with all three modalities |

For each clip, the video pipeline samples once per second, takes the largest detected face and averages frame probabilities before computing one loss per utterance. A detected face may belong to a listener. Speech uses mono 16 kHz audio and predicts neutral, anger, joy or sadness. Fear, disgust and surprise have zero speech probability. Missing signals stay absent.

The media heads use AdamW, seed 42, batches of 32, inverse-square-root class weights and 20 epochs at each of 0.001, 0.005 and 0.02. The fusion MLP and conversational GNN use raw aligned probabilities, with learning rates 0.005 and 0.01, up to 80 epochs and patience 15. The response policy separately applies temperature scaling and retains a 0.55 confidence floor. Explicit wording takes priority. Speech alone cannot trigger an acknowledgment or a human offer. Service facts, citations and authorization rules remain independent of emotion scores.

## Results

Both heads selected a learning rate of 0.001: epoch 3 for face and epoch 1 for speech. Development macro-F1 rose from 0.170 to 0.191 for face and from 0.230 to 0.237 for speech.

The [initial refit](meld-av-control.json) with the previous downstream settings scored 0.283 for fusion and 0.260 for GNN on development data. After inspecting this run, we expanded the search to all three existing `empath.train --sweep` profiles (16, 32 and 64 hidden units, two learning rates each). Development macro-F1 selected 16 hidden units for both: 0.400 for fusion and 0.319 for GNN. The previous `meld_ui` models scored 0.313 and 0.297 respectively. The final comparison includes changes to downstream training as well as features.

Seven-class test results on the same 135 utterances with all modalities available:

| Model | Previous macro-F1 | Updated macro-F1 | Previous accuracy | Updated accuracy |
|---|---:|---:|---:|---:|
| Face | 0.1653 | 0.1413 | 23.0% | 34.8% |
| Speech | 0.1596 | 0.1626 | 34.8% | 34.8% |
| Text | 0.3791 | 0.3791 | 55.6% | 55.6% |
| Fusion MLP | 0.2845 | 0.3121 | 44.4% | 53.3% |
| Conversational GNN | 0.2969 | 0.2045 | 45.2% | 43.7% |

Text remained strongest. The face head classified 40 of 63 neutral turns correctly but missed all disgust, fear and sadness examples. The GNN also missed every example of these three classes. Its development gain did not carry over to the test subset. The GNN is available for analysis; it does not decide service eligibility or handoff.

The fitted speech temperature was 8.622 from 128 supported development examples. Across **all 138** pilot test clips with speech, ten-bin expected calibration error fell from 0.615 to 0.212; top-label accuracy remained 35.5%. These figures cover a different sample from the original 2,610-clip speech study. The previous presentation records that earlier experiment. The updated offline HTML and speech lab use the new scores.

## Reproduction and rollback

From the project root with the existing MELD files, Python environment, FFmpeg and round 1 text overlay:

```sh
python -m scripts.cache_av
python -m scripts.tune_av
EMPATH_MODELS=models/meld_av_candidate python -m scripts.verify_av
```

The first command resumes from `data/av_embeddings/`; rebuild that cache if media or preprocessing changes. Training writes `data/meld_av/` and `models/meld_av_candidate/`, leaving the active bundle alone. Verification compares live predictions with cached results for one clip per test dialogue. Inspect `heads.json` for class counts, encoder revisions and validation trajectories, `speech_calibration.json` for calibration and `metrics.json` for confusion matrices. Deploy the complete candidate directory together after verification.

Restart applications after changing `EMPATH_MODELS`. Leave `EMPATH_SPEECH_CALIBRATION` unset for automatic pairing. Use `models/meld_ui` for original media heads with round 1 text or `models/research` for the original baseline.

The text encoder has prior MELD exposure. The same pilot test turns have been examined in earlier experiments. This small, single-seed study on acted dialogue cannot establish generalization to live callers, noisy microphones, new speakers or customer-support outcomes.
