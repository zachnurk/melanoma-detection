"""Majority-class baseline: always predict the most common training diagnosis. The CNN has to beat this.

uv run src/baselines/majority.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

REPO_DIR = Path(__file__).resolve().parents[2]

split_table = pd.read_csv(REPO_DIR / "data/split.csv")
train_labels = split_table.loc[split_table["split"] == "train", "dx"]
test_labels = split_table.loc[split_table["split"] == "test", "dx"]

# Proposal, Abstract: compare the model with a baseline that always predicts the most common diagnosis.
majority_class = train_labels.mode()[0]
majority_predictions = [majority_class] * len(test_labels)
baseline_metrics = {
    "_comment": "Computed by src/baselines/majority.py: predicts the most common training class for every test image in data/split.csv.",
    "predicts": majority_class,
    "accuracy": accuracy_score(test_labels, majority_predictions),
    "macro_f1": f1_score(test_labels, majority_predictions, average="macro", zero_division=0),
    "balanced_accuracy": balanced_accuracy_score(test_labels, majority_predictions),
    "melanoma_recall": recall_score(test_labels, majority_predictions, labels=["mel"], average="macro", zero_division=0),
}

baseline_metrics_path = REPO_DIR / "results/baselines/majority.json"
baseline_metrics_path.write_text(json.dumps(baseline_metrics, indent=2))
print(json.dumps(baseline_metrics, indent=2))
