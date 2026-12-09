# Catching Melanoma in Dermoscopy Images

Transfer learning on HAM10000. Built for CSC 422 (Fall 2026) at NC State with Srujan Ponnapalli and Yash Parakh.

**Best model:** ResNet-50 with a melanoma threshold of 0.20. Macro-F1 0.60, melanoma recall 0.82 on 1,504 held-out test images.

## The problem: a rare class that matters most

- **Data:** HAM10000, 10,015 dermoscopy images, 7 classes
- **Split:** 70/15/15, grouped by lesion so no lesion is in two splits
- **Test set:** 1,504 images, 168 melanomas
- **Goal:** high melanoma recall without wrecking the other classes
- **Why not accuracy:** 67% of images are `nv`, so a model that always says `nv` gets 0.67 accuracy and catches zero melanomas. We report macro-F1, balanced accuracy, and melanoma recall instead.

## Approach: simple baselines, then two CNNs

| Part | What we did |
|---|---|
| Majority baseline | Always predict `nv` |
| Metadata baseline | Age, sex, body site into logistic regression, kNN, tree |
| ABCD baseline | Hand-made shape and color features from a segmentation |
| Baseline scoring | 5-fold CV grouped by lesion, plus the test split |
| CNNs | ResNet-50 and EfficientNet-B0, ImageNet weights |
| Stage 1 | Train the new head, lr 1e-3, 5 epochs |
| Stage 2 | Fine-tune all layers, lr 1e-5, 10 epochs |
| Loss | Class-weighted cross entropy |
| Checkpoint | Best validation macro-F1 |

Baselines tell us how much the CNN actually adds. ABCD is the dermatologist checklist: segment the lesion, then measure asymmetry, border irregularity, color spread, and diameter.

![ABCD walkthrough](results/visuals/abcd_walkthrough.png)

### Training

Epoch 6 is where training switches from head-only training to full fine-tuning.

| ResNet-50 | EfficientNet-B0 |
|---|---|
| ![ResNet-50 training curves](results/visuals/resnet50_training_curves.png) | ![EfficientNet-B0 training curves](results/visuals/efficientnet_b0_training_curves.png) |

## Step 1: argmax, which did not aim at melanoma

Our first model predicted whichever class had the highest probability. It scored well overall (macro-F1 0.60, accuracy 0.75), but it caught only **103 of 168 melanomas** (recall 0.61, 95% CI [0.54, 0.69]). A missed melanoma is far worse than a false alarm, so this was not good enough.

![ResNet-50 argmax confusion matrix](results/visuals/resnet50_confusion_matrix.png)

## Step 2: flag melanoma at P(mel) >= 0.20

- **Rule:** predict `mel` if P(mel) >= t, else the top other class
- **Pick:** the highest t with validation melanoma recall >= 0.85
- **Result:** t = 0.20
- **Lower t:** more catches, many more false alarms

We chose t on validation only, so the test numbers stay honest. We'd rather flag cancer too much than not enough.

![Melanoma threshold sweep](results/visuals/resnet50_threshold_sweep.png)

### The rule catches 35 more melanomas

| | Melanomas caught | Recall (95% CI) | Accuracy |
|---|---|---|---|
| Argmax | 103 / 168 | 0.61 [0.54, 0.69] | 0.75 |
| t = 0.20 | 138 / 168 | 0.82 [0.76, 0.88] | 0.70 |

The 95% Wilson intervals do not overlap. The cost is 5 points of accuracy, mostly `nv` images now flagged as `mel`.

![ResNet-50 confusion matrix at t = 0.20](results/visuals/resnet50_t020_confusion_matrix.png)

## Results: the CNN beats every baseline

All scores are on the same 1,504 test images.

| Model | Macro-F1 | Bal. acc. | Mel recall | Accuracy |
|---|---|---|---|---|
| Majority (always nv) | 0.11 | 0.14 | 0.00 | 0.67 |
| Metadata + kNN | 0.22 | 0.22 | 0.10 | 0.67 |
| ABCD + logistic regression | 0.42 | 0.55 | 0.62 | 0.58 |
| EfficientNet-B0, argmax | 0.58 | 0.68 | 0.63 | 0.71 |
| EfficientNet-B0, t = 0.20 | 0.56 | 0.66 | 0.81 | 0.63 |
| ResNet-50, argmax | 0.60 | 0.67 | 0.61 | 0.75 |
| **ResNet-50, t = 0.20** | **0.60** | **0.67** | **0.82** | **0.70** |

Metadata alone barely beats guessing. ABCD features get melanoma recall to 0.62, but macro-F1 stays at 0.42. EfficientNet used the ResNet threshold of 0.20 without its own re-sweep.

![Model comparison](results/visuals/model_comparison.png)

## Grad-CAM: what the model looks at

Each heatmap shows the pixels that pushed the predicted class up, from the last ResNet-50 block (`layer4`). Caught melanomas light up the lesion. Misses drift to edges, skin, or a corner mark.

![Grad-CAM](results/visuals/resnet50_grad_cam.png)

## The 30 melanomas we still miss

- **Lighter lesions:** missed median darkness 112 vs 91 caught
- **Lower contrast:** 23 vs 34 (Mann-Whitney p < 0.001)
- **Head and neck:** scalp 3/4 missed, face 4/10 missed (small counts, so treat these as hints)
- **Men:** 21% missed vs 12% for women

Details in [results/resnet50/melanoma_misses.md](results/resnet50/melanoma_misses.md).

## Takeaways and limits

- CNN vs best baseline: +0.19 macro-F1
- Threshold: +35 melanomas caught for 5 points of accuracy. Choosing the decision rule on purpose matters as much as the model.
- Scores are not calibrated probabilities
- One fixed split; no repeated CNN runs
- Validation loss not tracked
- Random forest and gradient boosting baselines not run
- Dermoscopy only; phone photos are out of distribution

## Run it

1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Install packages: `uv sync`
3. Kaggle credentials: kaggle.com, Settings, API, Create New Token. Copy `.env.example` to `.env` and fill in the username and key.
4. Download the data (about 5.6 GB) into `data/raw/`, which git ignores:

```
uvx kaggle datasets download kmader/skin-cancer-mnist-ham10000 -p data/raw --unzip
```

Baselines (5-fold CV grouped by lesion, then one test score):

```
uv run src/baselines/majority.py
uv run src/baselines/metadata.py
uv run src/baselines/abcd_features.py
```

CNN training is slow on a laptop, so real runs go to a Kaggle GPU. Change settings in `src/config.py`, then:

```
./kaggle/setup.sh
```

Score a downloaded checkpoint on test (add `--argmax` for plain argmax), then rebuild the combined table:

```
uv run src/test/score_model.py --model models/best_resnet50_model.pt
uv run src/scripts/combine_results.py
```

## Repo structure

```
├── data/split.csv      # fixed lesion-grouped train/val/test split, used by every model
├── docs/               # proposal and decision log
├── kaggle/             # uploads src/ and starts a Kaggle GPU run
├── results/            # test scores per model, plus every chart in visuals/
└── src/
    ├── config.py       # every training setting
    ├── train.py        # two-stage CNN training
    ├── training/       # data, model, loop, metrics
    ├── baselines/      # majority, metadata, ABCD
    ├── test/           # score a checkpoint, ABCD feature checks
    └── scripts/        # split, threshold sweep, Grad-CAM, plots
```
