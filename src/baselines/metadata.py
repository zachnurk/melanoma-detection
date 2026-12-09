"""Tier 1 baselines: logistic regression, k-NN, and a decision tree on age, sex, and
body site (no pixels). Issue #2.

uv run src/baselines/metadata.py --data-dir data/raw

Each model gets 5-fold cross-validation on the train + val rows of data/split.csv,
grouped by lesion_id so no lesion lands in two folds. Then it is refit on all
train + val rows and scored once on test. Writes results/baselines/metadata.json.

abcd_features.py imports cross_validate_and_test from here for the tier 2 baselines.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

REPO_DIR = Path(__file__).resolve().parents[2]
CROSS_VALIDATION_FOLDS = 5
RANDOM_SEED = 422


def make_classifiers():
    """The three models. Logistic regression and the tree weight rare classes up,
    like the CNN's weighted loss. k-NN has no class weights."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000
        ),
        "knn": KNeighborsClassifier(n_neighbors=15),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=8, random_state=RANDOM_SEED
        ),
    }


def score_predictions(true_labels, predicted_labels):
    """The project's metrics, plus plain accuracy for comparison with majority.py."""
    return {
        "macro_f1": f1_score(
            true_labels, predicted_labels, average="macro", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predicted_labels),
        "melanoma_recall": recall_score(
            true_labels,
            predicted_labels,
            labels=["mel"],
            average="macro",
            zero_division=0,
        ),
        "accuracy": accuracy_score(true_labels, predicted_labels),
    }


def cross_validate_and_test(feature_table, numeric_columns, categorical_columns):
    """5-fold grouped CV on train + val, then one test score, for each classifier.

    feature_table needs the feature columns plus lesion_id, dx, and split.
    """
    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric_columns,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
        ]
    )
    feature_columns = numeric_columns + categorical_columns
    development_rows = feature_table[feature_table["split"] != "test"]
    test_rows = feature_table[feature_table["split"] == "test"]
    fold_splitter = StratifiedGroupKFold(
        n_splits=CROSS_VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    fold_index_pairs = list(
        fold_splitter.split(
            development_rows,
            development_rows["dx"],
            groups=development_rows["lesion_id"],
        )
    )

    results_by_classifier = {}
    for classifier_name, classifier in make_classifiers().items():
        fold_scores = []
        for fold_train_positions, fold_holdout_positions in fold_index_pairs:
            fold_train_rows = development_rows.iloc[fold_train_positions]
            fold_holdout_rows = development_rows.iloc[fold_holdout_positions]
            fold_model = make_pipeline(preprocessing, classifier).fit(
                fold_train_rows[feature_columns], fold_train_rows["dx"]
            )
            fold_scores.append(
                score_predictions(
                    fold_holdout_rows["dx"],
                    fold_model.predict(fold_holdout_rows[feature_columns]),
                )
            )
        final_model = make_pipeline(preprocessing, classifier).fit(
            development_rows[feature_columns], development_rows["dx"]
        )
        test_scores = score_predictions(
            test_rows["dx"], final_model.predict(test_rows[feature_columns])
        )
        results_by_classifier[classifier_name] = {
            "cv_mean": {
                metric_name: float(np.mean([fold[metric_name] for fold in fold_scores]))
                for metric_name in fold_scores[0]
            },
            "cv_std": {
                metric_name: float(np.std([fold[metric_name] for fold in fold_scores]))
                for metric_name in fold_scores[0]
            },
            "test": test_scores,
        }
        print(
            f"{classifier_name:20s} cv macro_f1 "
            f"{results_by_classifier[classifier_name]['cv_mean']['macro_f1']:.3f}"
            f"  test macro_f1 {test_scores['macro_f1']:.3f}"
            f"  balanced_acc {test_scores['balanced_accuracy']:.3f}"
            f"  mel_recall {test_scores['melanoma_recall']:.3f}",
            flush=True,
        )
    return results_by_classifier


def main():
    """Joins HAM10000 metadata to the split and runs the three classifiers."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    command_line_arguments = argument_parser.parse_args()

    split_table = pd.read_csv(REPO_DIR / "data/split.csv")
    ham_metadata = pd.read_csv(
        next(command_line_arguments.data_dir.rglob("HAM10000_metadata.csv"))
    )
    feature_table = split_table.merge(
        ham_metadata[["image_id", "age", "sex", "localization"]], on="image_id"
    )
    assert len(feature_table) == len(split_table), "metadata is missing some images"

    # "unknown" sex or site stays its own category; missing ages get the median.
    results_by_classifier = cross_validate_and_test(
        feature_table, ["age"], ["sex", "localization"]
    )
    output_path = REPO_DIR / "results/baselines/metadata.json"
    output_path.write_text(
        json.dumps(
            {
                "_comment": "Computed by src/baselines/metadata.py. "
                "Features: age, sex, body site. cv = 5-fold grouped by lesion "
                "on train + val; test = refit on train + val, scored once.",
                **results_by_classifier,
            },
            indent=2,
        )
    )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
