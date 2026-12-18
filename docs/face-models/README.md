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

Per-class recall of ResNet18 pretrained (test, 1,808/2,284 correct, accuracy 79.16%): Happy 91.1%,
SillyFace 95.5%, Fear 78.0%, Sad 76.9%, Neutral 76.7%, Surprise 75.8%, Anger 72.7%, Content 68.8%,
Disgust 50.6%. Disgust is most often confused with Sad (19.0%). The notebook's saved classification
report shows 77% and conflicting recall values. Use the test cell and per-class counts together
until the original notebook can be rerun.

## What the VGG16 curves show

Both variants peaked at 21.98% validation accuracy in epoch one and stopped after five more
epochs without improvement. Training accuracy stayed around 21–22%. Check predictions by class,
trainable layers and gradient norms before attributing the plateau to any specific cause.

## Reading the ResNet result

- The pretrained model led by 2.87 validation points (79.23% vs 76.36%) in this run.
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
