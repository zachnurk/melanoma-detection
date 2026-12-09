"""Scores a trained model (a best_*_model.pt from Kaggle) on the test split of data/split.csv.

uv run src/test/score_model.py --model models/best_resnet50_model.pt
uv run src/test/score_model.py --model models/best_resnet50_model.pt --argmax

Gives the same numbers train.py printed at the end of that run, so you can check
a downloaded model without retraining. It never trains or tunes anything.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))  # so config and training/ import the same way they do in train.py

import config  # noqa: E402
from training.data import load_image_metadata, make_loaders  # noqa: E402
from training.metrics import score_test_set  # noqa: E402
from training.model import load_trained_model, pick_compute_device  # noqa: E402

SPLIT_CSV_PATH = SRC_DIR.parent / "data/split.csv"


def main():
    """Loads the checkpoint, scores the test split, and writes results/<architecture>/results.json
    (results_argmax.json with --argmax)."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--model", type=Path, required=True, help="path to a best_*_model.pt")
    argument_parser.add_argument("--data-dir", type=Path, default=SRC_DIR.parent / "data/raw")
    argument_parser.add_argument("--argmax", action="store_true", help="plain argmax, no melanoma threshold")
    argument_parser.add_argument("--out", type=Path, help="default: results/<architecture>/results[_argmax].json")
    command_line_arguments = argument_parser.parse_args()

    image_metadata = load_image_metadata(command_line_arguments.data_dir, SPLIT_CSV_PATH)
    test_loader = make_loaders(image_metadata, config.BATCH_SIZE, loader_worker_count=4)["test"]

    compute_device = pick_compute_device()
    model = load_trained_model(command_line_arguments.model, compute_device)

    melanoma_threshold = None if command_line_arguments.argmax else config.MELANOMA_THRESHOLD
    test_set_metrics = score_test_set(model, test_loader, compute_device, melanoma_threshold)
    # best_efficientnet_b0_model.pt -> efficientnet_b0
    architecture = command_line_arguments.model.stem.removeprefix("best_").removesuffix("_model")
    results_file_name = "results_argmax.json" if command_line_arguments.argmax else "results.json"
    test_metrics_path = command_line_arguments.out or SRC_DIR.parent / "results" / architecture / results_file_name
    test_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    test_metrics_path.write_text(json.dumps(test_set_metrics, indent=2))
    print(f"wrote {test_metrics_path}")
    print(f"test macro_f1 {test_set_metrics['macro_f1']:.4f}  "
          f"balanced_accuracy {test_set_metrics['balanced_accuracy']:.4f}  "
          f"melanoma_recall {test_set_metrics['melanoma_recall']:.4f}")


if __name__ == "__main__":
    main()
