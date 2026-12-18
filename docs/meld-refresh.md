# MELD fine-tuning and retraining

This experiment keeps the original application checkpoints in `models/research/`. It uses the seven MELD labels in `empath/recognition.py`. The speech and face encoders remain fixed.

## Results

The first epoch had the highest development macro-F1 (0.4066). Epochs two and three scored 0.3934 and 0.4001, triggering early stopping. The saved checkpoint reproduced the selected development score when reloaded.

| Full text test (2,610 turns) | Correct | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Original | 1,250 | 47.89% | 0.355 |
| Fine-tuned | 1,598 | 61.23% | 0.405 |
| Round 2, class-weighted | 1,510 | 57.85% | 0.419 |

Of the 348 additional correct classifications, 337 came from neutral examples. Fear recall fell from 10/50 to 5/50 and sadness recall fell from 41/208 to 33/208. The overall gain gives little evidence of improved detection of distressed customers.

| Matched pilot (135 turns) | Original accuracy / macro-F1 | Retrained with original features | Retrained with tuned text |
|---|---:|---:|---:|
| Text | 44.44% / 0.309 | unchanged | 55.56% / 0.379 |
| Fusion | 45.93% / 0.090 | 40.00% / 0.272 | 44.44% / 0.284 |
| Graph | 40.00% / 0.133 | 37.04% / 0.247 | 45.19% / 0.297 |

Much of the round 1 macro-F1 improvement appeared with the revised training settings alone. Fusion predicted neutral 40 times after retraining with tuned text, down from 134.

### Round 2: what changed?

Round 2 peaked at epoch 4 (validation macro-F1 0.4003), behind round 1 (0.4066). Round 1 remains the validation choice. Round 2 improved test macro-F1 by 0.014 but lost 3.37 percentage points of accuracy. Correct predictions rose for fear (5 → 14 of 50), disgust (10 → 20 of 68), sadness (33 → 49 of 208) and surprise (169 → 185 of 281). They fell for neutral (1,004 → 873 of 1,256) and anger (133 → 125 of 345). Joy stayed at 244 of 402.

| Matched pilot, round 2 (135 turns) | Accuracy | Macro-F1 |
|---|---:|---:|
| Text | 54.81% | 0.395 |
| Fusion | 51.11% | 0.343 |
| Graph | 50.37% | 0.358 |

Text still leads on both measures. The round 2 fusion model predicted neutral 43 times. Full training outputs stay local under `models/meld_refresh/` and `models/meld_balanced/`.

## Which model runs in the UI?

The service desk, review lab, speech lab and terminal use **round 1** by default. The service desk and review lab also load the corresponding fusion and graph weights. Their matched test macro-F1 scores are 0.284 and 0.297. The round 2 scores in the comparison are experimental. The original face and speech models, speech calibration, retrieval and handoff rules remain in place.

`models/meld_ui/text.safetensors` contains the trained final transformer block and classifier. The loader applies them to the pinned public base (`0e1cd914e3d46199ed785853e12b57304e04178b`). After reproducing round 1, run `python -m scripts.export_ui` to rebuild the bundle. The exporter checks all 105 tensors against the full checkpoint. Keep the matching fusion, graph and metrics files together. Restart Streamlit after changing models. For the original configuration use `EMPATH_MODELS=models/research`.

The packaged UI encoder reproduced the full round 1 confusion matrix across 2,610 MELD test turns (61.23% accuracy, 0.405 macro-F1). Both configurations passed the eight scripted care scenarios with identical recorded results, including 3/3 expected escalations across 16 turns and no false positives. This comparison covers actions and evidence checks; emotion scores and wording can differ.

### Check the integration

From the project root, activate the full environment. With the models already cached, Chrome and Playwright installed, run each test module in a separate process to release model memory between browser tests:

```sh
for file in tests/test_*.py; do
  HF_HUB_OFFLINE=1 python -m unittest "$file" || break
done
```

The live call test uses a synthetic microphone and a video fixture from the research workspace. For a checkout without that fixture, run `python -m unittest tests.test_runtime_models tests.test_interface` to check model selection, the speech lab, the review table and the customer-to-agent flow. In the speech lab, the duplicate-charge sample produced 59.0% adjusted neutral text with round 1 versus 46.0% with the original model. Both produced the same calibrated voice score and no extra opening.

## How to repeat the experiment

Use the project environment from the [README](../README.md), the locally available MELD annotations and the original `data/features` cache. The cache covers the first 16 dialogues per split. The raw data and trained weights for this experiment stay local. Run from the project root; rerunning replaces the experimental outputs.

```sh
HF_HUB_OFFLINE=1 venv/bin/python -m empath.finetune \
  --layers 1 --lr 0.00002 --batch-size 32 --epochs 4 --patience 2 \
  --output models/meld_refresh/text
HF_HUB_OFFLINE=1 venv/bin/python -m scripts.evaluate_refresh
HF_HUB_OFFLINE=1 venv/bin/python -m empath.finetune \
  --base models/meld_refresh/text --balance --layers 2 --lr 0.00001 \
  --batch-size 32 --epochs 4 --patience 2 --output models/meld_balanced/text
HF_HUB_OFFLINE=1 venv/bin/python -m scripts.evaluate_refresh --run balanced
```

The first command updates the final transformer block and classifier of `j-hartmann/emotion-english-distilroberta-base` using AdamW, seed 42 and 9,989 training utterances. The best macro-F1 across 1,109 development utterances selects the checkpoint. The second command evaluates both text checkpoints on all 2,610 official test utterances and refreshes text scores for the smaller multimodal cache. It checks speaker, turn ID, transcript and label alignment before reusing face and speech scores.

For the fusion and graph models, the second command trains two versions of each model on 168 training turns and selects checkpoints on 168 development turns. Both use inverse training-class frequencies in cross-entropy, learning rates 0.005 and 0.01, up to 80 epochs, patience 15 and seed 42. The control uses the original text scores. The other version uses the tuned scores. The historical pilot used different training settings; comparing the two new runs isolates the change in text features more closely.

The [metrics file](meld-refresh.json) includes development scores, confusion matrices (actual rows, predicted columns) and the original matched results. The multimodal comparison uses the 135 of 138 pilot test turns with all three streams available. The tuned encoder sees its own training examples when generating downstream training features. Out-of-fold features would give a stronger check against overfitting.

Round 2 starts with the best round 1 checkpoint. It updates two transformer blocks and the classification head, halves the learning rate, and weights the text loss by the inverse square root of training class frequency. The two downstream models use the same settings as in round 1. See [round 2 metrics](meld-balanced.json). Multiple settings changed together, so this experiment cannot isolate the effect of weighting alone.

The upstream model used MELD during development, so training overlap cannot be ruled out. We inspected round 1 test errors before designing round 2. Validation macro-F1 selects the checkpoint, but the reused test set is exploratory. This single-seed experiment on acted dialogue does not measure live customer outcomes.
