"""Sweeps a melanoma decision threshold t on a trained model's val and test predictions.

uv run src/scripts/sweep_melanoma_threshold.py
uv run src/scripts/sweep_melanoma_threshold.py --model models/best_resnet50_model.pt

Rule: if P(mel) >= t, predict mel. Otherwise predict the most likely non-mel class.
For each t from 0.05 to 0.50 it records melanoma recall, melanoma precision, and
macro-F1. Pick t on val only; the test columns are for the final report.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))  # so config and training/ import like in train.py

import config
from training.data import load_image_metadata, make_loaders
from training.metrics import (
    MELANOMA_CLASS_INDEX,
    macro_f1,
    predict_class_probabilities,
    predict_with_melanoma_threshold,
)
from training.model import load_trained_model, pick_compute_device

MELANOMA_THRESHOLDS = np.round(np.arange(0.05, 0.501, 0.05), 2)


def score_threshold(true_labels, predicted_labels):
    """Melanoma recall, melanoma precision, and macro-F1 for one set of predictions."""
    is_true_melanoma = true_labels == MELANOMA_CLASS_INDEX
    is_predicted_melanoma = predicted_labels == MELANOMA_CLASS_INDEX
    return {
        "mel_recall": recall_score(is_true_melanoma, is_predicted_melanoma),
        "mel_precision": precision_score(
            is_true_melanoma, is_predicted_melanoma, zero_division=0
        ),
        "macro_f1": macro_f1(true_labels, predicted_labels),
    }


def main():
    """Runs the model once per split, then scores every threshold."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--model", type=Path, default=SRC_DIR.parent / "models/best_resnet50_model.pt"
    )
    argument_parser.add_argument(
        "--data-dir", type=Path, default=SRC_DIR.parent / "data/raw"
    )
    argument_parser.add_argument(
        "--out",
        type=Path,
        default=SRC_DIR.parent / "results/resnet50/melanoma_threshold_sweep.csv",
    )
    command_line_arguments = argument_parser.parse_args()

    image_metadata = load_image_metadata(
        command_line_arguments.data_dir, SRC_DIR.parent / "data/split.csv"
    )
    loader_by_split = make_loaders(image_metadata, config.BATCH_SIZE, 4)
    compute_device = pick_compute_device()
    model = load_trained_model(command_line_arguments.model, compute_device)

    sweep_rows = [{"threshold": threshold} for threshold in MELANOMA_THRESHOLDS]
    for split_name in ("val", "test"):
        true_labels, class_probabilities = predict_class_probabilities(
            model, loader_by_split[split_name], compute_device
        )
        argmax_scores = score_threshold(true_labels, class_probabilities.argmax(axis=1))
        print(f"{split_name} plain argmax: {argmax_scores}")
        for sweep_row in sweep_rows:
            threshold_predictions = predict_with_melanoma_threshold(
                class_probabilities, sweep_row["threshold"]
            )
            threshold_scores = score_threshold(true_labels, threshold_predictions)
            for metric_name, metric_value in threshold_scores.items():
                sweep_row[f"{split_name}_{metric_name}"] = round(metric_value, 4)

    with command_line_arguments.out.open("w", newline="") as sweep_csv_file:
        csv_writer = csv.DictWriter(sweep_csv_file, fieldnames=list(sweep_rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(sweep_rows)
    print(f"wrote {command_line_arguments.out}")
    for sweep_row in sweep_rows:
        print(sweep_row)


if __name__ == "__main__":
    main()
