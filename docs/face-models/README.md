# Face-emotion model comparison (separate study)

Source: [`models/train.ipynb`](../../models/train.ipynb). Figures in this folder were extracted from the notebook's saved outputs, not re-run.

> **Scope warning.** This is a separate face-emotion experiment. It uses a 9-class face dataset
> (Anger, Content, Disgust, Fear, Happy, Neutral, Sad, SillyFace, Surprise) with 2,284 test images,
> not MELD and not the 7-class EmpathAI label set. Its numbers must not be merged into EmpathAI's
> speech, text or fusion metrics. It is useful only as a comparison of VGG16 versus ResNet18 on a
> face-classification task.

## Results

| Model | Best epoch | Best validation accuracy | Test accuracy |
|---|---:|---:|---:|
| ResNet18, ImageNet pretrained | 34 | **79.23%** | **79.16%** |
| ResNet18, trained from scratch | 39 | 76.36% | not reported |
| Simple CNN (baseline) | 49 | 68.32% | not reported |
| VGG16, ImageNet pretrained | 1 | 21.98% | not reported |
| VGG16, trained from scratch | 1 | 21.98% | not reported |

Test accuracy was computed only for the globally best model, so the table mixes validation and test
figures. The five models were otherwise trained on the same splits with the same schedule
(50 epochs, patience 5, Adam-family optimiser, seed 42).

Per-class performance of ResNet18 pretrained (test, 2,284 images, accuracy 77%): Happy 91.1%,
SillyFace 95.5%, Fear 78.0%, Sad 76.9%, Neutral 76.7%, Surprise 75.8%, Anger 72.7%, Content 68.8%,
Disgust 50.6%. Content has the lowest F1 (0.47); Disgust is most often confused with Sad (19.0%).

## Why VGG16 failed

Both VGG16 variants stopped at 21.98% after five epochs, and their training curves are flat. This is
not a case of a strong model that generalises poorly — the model never learned:

- Training accuracy stayed at 21.4–21.8%, so the failure is not overfitting.
- Loss stayed near 1.96, close to the uniform-guess value of ln(9) ≈ 2.197.
- Pretrained and from-scratch VGG16 produced **identical** validation accuracy (21.98%), which means
  the backbone weights made no difference to the output.
- 21.98% is approximately the share of the Neutral class (501 / 2,284 = 21.9%), consistent with the
  network collapsing to a single prediction.

The most likely causes, none of which can be confirmed from the notebook alone:

1. Early stopping (patience 5) fired at epoch 5, before the newly initialised classifier head could
   move. The plateau scheduler also dropped the learning rate to 3e-4 at that point.
2. A single learning rate of 1e-3 for the whole network is high for VGG16 with BatchNorm; the
   backbone may have been pushed into a saturated state.
3. If the pretrained backbone was frozen, only the head was training, and five epochs is far too
   short for a 9-way head on this dataset.

A fair VGG16 comparison needs a lower backbone learning rate, a warm-up or head-only phase, and a
longer patience. Until then, the VGG rows should be reported as an unsuccessful run, not as evidence
that VGG16 is a weaker architecture.

## Reading the ResNet result

- Pretrained beats from-scratch by 2.87 points (79.23% vs 76.36%) in validation. With roughly 2,300
  validation images the standard error of that difference is about 1.2 points, so this is a modest
  advantage, not a decisive one.
- Both ResNet18 runs trained normally, with validation accuracy tracking training accuracy closely
  and no sign of severe overfitting.
- Single seed, single split, no confidence intervals and no repeated runs, so differences of two or
  three points should not be treated as reliable rankings.

## Files

| File | Contents |
|---|---|
| `training-simple-cnn.png` | Accuracy and loss curves, baseline CNN |
| `training-vgg16-pretrained.png` | Flat curves showing the failed VGG16 run |
| `training-vgg16-manual.png` | Flat curves, from-scratch VGG16 |
| `training-resnet18-pretrained.png` | Converging ResNet18 curves |
| `training-resnet18-manual.png` | Converging from-scratch ResNet18 curves |
| `model-comparison.png` | Best validation accuracy, all five models |
| `confusion-matrix.png` | Row-normalised confusion matrix, best model |
| `per-class-accuracy.png` | Per-class test accuracy, best model |
| `sample-predictions.png` | 30 random test images with predicted and true labels |

Reproduce only with the original face dataset and the `all_models.py` module referenced by the
notebook, neither of which is part of this repository. The notebook paths point to a Windows machine
(`C:\Users\anind\...`), so it does not run here as-is.
