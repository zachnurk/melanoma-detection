"""Fine-tune an ImageNet ResNet-50 on HAM10000 in two stages: new head only, then the whole network.

Local:  uv run src/train.py --data-dir data/raw
Kaggle: kaggle/train_kernel.py runs this with --data-dir /kaggle/input

The building blocks live in src/training/: data.py, model.py, loop.py, metrics.py.
"""
import argparse
import json
from pathlib import Path

import torch

import config
from training.data import load_image_metadata, make_loaders
from training.metrics import score_test_set
from training.loop import run_stage
from training.model import build_model, freeze_backbone, make_weighted_loss, pick_compute_device, unfreeze_all

REPO_DIR = Path(__file__).resolve().parent.parent
SPLIT_CSV_PATH = REPO_DIR / "data/split.csv"
DATA_LOADER_WORKERS = 4


def main():
    """Loads data, builds the model, trains both stages, scores the test set, and writes metrics.json."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    argument_parser.add_argument("--out-dir", type=Path, default=Path("results") / config.ARCHITECTURE)
    command_line_arguments = argument_parser.parse_args()
    command_line_arguments.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.RANDOM_SEED)

    # 1. Data
    image_metadata = load_image_metadata(command_line_arguments.data_dir, SPLIT_CSV_PATH)
    print(image_metadata["split"].value_counts().to_dict(), flush=True)
    loader_by_split = make_loaders(image_metadata, config.BATCH_SIZE, DATA_LOADER_WORKERS)

    # 2. Model
    compute_device = pick_compute_device()
    print(f"device: {compute_device}", flush=True)
    model = build_model().to(compute_device)
    train_class_indices = image_metadata.loc[image_metadata["split"] == "train", "class_index"].to_numpy()
    loss_function = make_weighted_loss(train_class_indices, compute_device)

    # 3. Train in two stages, keeping the checkpoint with the best validation macro-F1
    best_model_path = command_line_arguments.out_dir / f"best_{config.ARCHITECTURE}_model.pt"
    epoch_history = []
    best_val_macro_f1 = -1.0

    # 3a. Stage 1: FREEZE the pretrained backbone and train only the new 7-class head
    freeze_backbone(model)
    best_val_macro_f1 = run_stage(
        "head", config.HEAD_EPOCHS, config.HEAD_LEARNING_RATE,
        model, loader_by_split, loss_function, compute_device, best_model_path, best_val_macro_f1, epoch_history,
    )

    # 3b. Stage 2: UNFREEZE everything and fine-tune the whole network at a low learning rate
    unfreeze_all(model)
    best_val_macro_f1 = run_stage(
        "finetune", config.FINETUNE_EPOCHS, config.FINETUNE_LEARNING_RATE,
        model, loader_by_split, loss_function, compute_device, best_model_path, best_val_macro_f1, epoch_history,
    )

    # 4. Test once, with the checkpoint that did best on validation
    model.load_state_dict(torch.load(best_model_path, map_location=compute_device))
    test_set_metrics = score_test_set(model, loader_by_split["test"], compute_device)
    test_set_metrics["settings"] = {name: value for name, value in vars(config).items() if name.isupper()}
    test_set_metrics["best_val_macro_f1"] = best_val_macro_f1
    test_set_metrics["epoch_history"] = epoch_history
    (command_line_arguments.out_dir / "metrics.json").write_text(json.dumps(test_set_metrics, indent=2))
    print(f"test macro_f1 {test_set_metrics['macro_f1']:.4f}  "
          f"balanced_accuracy {test_set_metrics['balanced_accuracy']:.4f}  "
          f"melanoma_recall {test_set_metrics['melanoma_recall']:.4f}", flush=True)


if __name__ == "__main__":
    main()
