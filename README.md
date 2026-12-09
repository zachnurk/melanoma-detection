# Catching Melanoma in Dermoscopy Images

Transfer learning on HAM10000 (10,015 dermoscopy images, 7 classes). Built for CSC 422 (Fall 2026) at NC State with Srujan Ponnapalli and Yash Parakh.

**Best model:** ResNet-50 with a melanoma threshold of 0.20. Macro-F1 0.60, melanoma recall 0.82 on 1,504 held-out test images.

## Run inference

1. Install [uv](https://docs.astral.sh/uv/), then the packages:
   ```
   uv sync
   ```
2. Download the dataset (about 5.6 GB) into `data/raw/`. This needs a Kaggle API token in `.env` (copy `.env.example`):
   ```
   uvx kaggle datasets download kmader/skin-cancer-mnist-ham10000 -p data/raw --unzip
   ```
3. Download the trained models into `models/`:
   ```
   gh release download v1.0 -R zachnurk/melanoma-detection -D models
   ```
4. Score a model on the test split:
   ```
   uv run src/test/score_model.py --model models/best_resnet50_model.pt
   ```

| Flag | Effect |
|---|---|
| `--model models/best_efficientnet_b0_model.pt` | Score EfficientNet-B0 instead |
| `--argmax` | Plain argmax, no melanoma threshold |
| `--out <file>` | Where to write the scores (default `results/<model>/results.json`) |

It prints the test scores and writes them to JSON. To retrain, change `src/config.py` and run `uv run src/train.py` (slow without a GPU; `./kaggle/setup.sh` runs it on a Kaggle GPU).

## The problem

- **Split:** 70/15/15, grouped by lesion so no lesion is in two splits. Test set: 1,504 images, 168 melanomas.
- **Goal:** high melanoma recall without wrecking the other classes.
- **Why not accuracy:** 67% of images are `nv`, so always guessing `nv` scores 0.67 and catches zero melanomas.

## Approach

- **Baselines:** majority class; metadata (age, sex, body site) into logistic regression, kNN, tree; ABCD shape and color features from a segmentation.
- **CNNs:** ResNet-50 and EfficientNet-B0 with ImageNet weights. Train the new head 5 epochs (lr 1e-3), then fine-tune all layers 10 epochs (lr 1e-5). Class-weighted loss, best checkpoint by validation macro-F1.

![ABCD walkthrough](results/visuals/abcd_walkthrough.png)

| ResNet-50 training | EfficientNet-B0 training |
|---|---|
| ![ResNet-50 training curves](results/visuals/resnet50_training_curves.png) | ![EfficientNet-B0 training curves](results/visuals/efficientnet_b0_training_curves.png) |

## Step 1: argmax missed too many melanomas

Our first model predicted the class with the highest probability. It caught only **103 of 168 melanomas** (recall 0.61), and a missed melanoma is far worse than a false alarm.

![ResNet-50 argmax confusion matrix](results/visuals/resnet50_confusion_matrix.png)

## Step 2: flag melanoma at P(mel) >= 0.20

Predict `mel` if P(mel) >= t, else the top other class. We picked the highest t with validation melanoma recall >= 0.85, which gave t = 0.20. We chose it on validation only, so the test numbers stay honest.

![Melanoma threshold sweep](results/visuals/resnet50_threshold_sweep.png)

| | Melanomas caught | Recall (95% CI) | Accuracy |
|---|---|---|---|
| Argmax | 103 / 168 | 0.61 [0.54, 0.69] | 0.75 |
| t = 0.20 | 138 / 168 | 0.82 [0.76, 0.88] | 0.70 |

35 more melanomas caught for 5 points of accuracy, mostly `nv` images now flagged as `mel`.

![ResNet-50 confusion matrix at t = 0.20](results/visuals/resnet50_t020_confusion_matrix.png)

## Results

| Model | Macro-F1 | Bal. acc. | Mel recall | Accuracy |
|---|---|---|---|---|
| Majority (always nv) | 0.11 | 0.14 | 0.00 | 0.67 |
| Metadata + kNN | 0.22 | 0.22 | 0.10 | 0.67 |
| ABCD + logistic regression | 0.42 | 0.55 | 0.62 | 0.58 |
| EfficientNet-B0, argmax | 0.58 | 0.68 | 0.63 | 0.71 |
| EfficientNet-B0, t = 0.20 | 0.56 | 0.66 | 0.81 | 0.63 |
| ResNet-50, argmax | 0.60 | 0.67 | 0.61 | 0.75 |
| **ResNet-50, t = 0.20** | **0.60** | **0.67** | **0.82** | **0.70** |

![Model comparison](results/visuals/model_comparison.png)

## What the model looks at, and what it misses

Grad-CAM on the last ResNet-50 block: caught melanomas light up the lesion, while misses drift to edges, skin, or a corner mark.

![Grad-CAM](results/visuals/resnet50_grad_cam.png)

The 30 missed melanomas are lighter (median darkness 112 vs 91) and lower contrast (23 vs 34, p < 0.001) than caught ones. Details in [melanoma_misses.md](results/resnet50/melanoma_misses.md).

## Limits

- Scores are not calibrated probabilities
- One fixed split; no repeated CNN runs
- Dermoscopy only; phone photos are out of distribution

## Repo layout

| Path | What |
|---|---|
| `src/test/score_model.py` | Inference: score a checkpoint on the test split |
| `src/train.py`, `src/config.py` | Two-stage training and its settings |
| `src/baselines/` | Majority, metadata, ABCD baselines |
| `src/scripts/` | Split, threshold sweep, Grad-CAM, plots |
| `data/split.csv` | Fixed train/val/test split used by every model |
| `results/` | Test scores per model and every chart |
| `docs/` | Proposal and decision log |
