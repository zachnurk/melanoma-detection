# Important Decisions

One sentence each, newest first. Add a dated entry for each decision that changes the plan, the data, or how we train.

## 2026-11-15

1. At test time we predict melanoma whenever P(mel) >= 0.20 (`MELANOMA_THRESHOLD` in `src/config.py`), chosen on val to catch more melanomas: val melanoma recall rises from 0.69 to 0.85 while macro-F1 drops only from 0.610 to 0.601 (see `results/resnet50/melanoma_threshold_sweep.csv`).
   - A false negative is a missed cancer; a false positive is just a second look. We trade precision for recall.
   - Optimized: melanoma recall, using the highest threshold with val recall >= 0.85.
   - Test: recall 0.613 to 0.821, precision 0.448 to 0.331, macro-F1 flat.
2. We explain the model with Grad-CAM on ResNet-50's last block (`layer4[-1]`), for each image's predicted class, on 8 test images: 4 caught melanomas, 2 missed melanomas, and 2 false alarms (`src/scripts/plot_grad_cam.py`, output `results/visuals/resnet50_grad_cam.png`).

## 2026-10-02

1. We use PyTorch instead of TensorFlow, for torchvision's ResNet-50 weights, Grad-CAM support, and Apple GPU training.
2. We train on Kaggle instead of Colab, because HAM10000 is hosted there and outputs persist.
3. We use uv instead of pip, so `uv.lock` gives everyone the same package versions.
4. All runs go to one shared Kaggle notebook, [CSC 422 Team 22](https://www.kaggle.com/code/zachnurk/csc-422-team-22), while code lives only in GitHub.
5. Every model uses the fixed lesion-grouped 70/15/15 split in `data/split.csv`, with no fallback.
6. Only the cheap baselines get 5-fold cross-validation, since each CNN run costs hours of GPU time.
7. We judge models on macro-F1, balanced accuracy, and melanoma recall, because always predicting `nv` already scores 0.668 accuracy.
8. We use a class-weighted loss instead of the proposal's oversampling for class imbalance (team to confirm).
9. Every training setting lives only in `src/config.py`, and each run saves those settings in `metrics.json`.
10. `src/` is split into `train.py` (entry point), `training/`, `baselines/`, and `scripts/`, so it is clear what each file does.
11. We keep code minimal: `train.py` takes only `--data-dir` and `--out-dir`, with no smoke-test mode and no per-image dataclass.
