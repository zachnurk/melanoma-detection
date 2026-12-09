"""Collects every model's test scores into one file, results/all_results.json.

uv run src/scripts/combine_results.py

Rerun after any baseline or CNN result changes. Sources:
  majority      results/baselines/majority.json   (src/baselines/majority.py)
  tier 1        results/baselines/metadata.json   (src/baselines/metadata.py)
  tier 2        results/baselines/abcd.json       (src/baselines/abcd_features.py)
  each CNN      results/<architecture>/results.json and results_argmax.json
                (src/test/score_model.py, with and without --argmax)
"""

import json
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
CNN_ARCHITECTURES = ["resnet50", "efficientnet_b0"]
TEST_METRIC_NAMES = ["macro_f1", "balanced_accuracy", "melanoma_recall", "accuracy"]


def read_json(relative_path):
    """Loads one result file from the repo."""
    return json.loads((REPO_DIR / relative_path).read_text())


def cnn_scores(cnn_metrics, rule_description):
    """Test scores from a CNN metrics file; accuracy comes from the confusion matrix."""
    confusion_matrix = cnn_metrics["confusion_matrix"]
    correct_count = sum(
        confusion_matrix[row][row] for row in range(len(confusion_matrix))
    )
    total_count = sum(map(sum, confusion_matrix))
    return {
        "prediction_rule": rule_description,
        "test": {
            "macro_f1": cnn_metrics["macro_f1"],
            "balanced_accuracy": cnn_metrics["balanced_accuracy"],
            "melanoma_recall": cnn_metrics["melanoma_recall"],
            "accuracy": correct_count / total_count,
        },
    }


def main():
    """Reads each source file and writes the combined JSON."""
    majority_metrics = read_json("results/baselines/majority.json")
    combined_results = {
        "_comment": "Made by src/scripts/combine_results.py. Every test score uses "
        "the test rows of data/split.csv. Baselines also report 5-fold CV on "
        "train + val, grouped by lesion.",
        "majority": {
            "predicts": majority_metrics["predicts"],
            "test": {name: majority_metrics[name] for name in TEST_METRIC_NAMES},
        },
    }
    for tier_name, results_path in (
        ("tier1_metadata", "results/baselines/metadata.json"),
        ("tier2_abcd", "results/baselines/abcd.json"),
    ):
        baseline_results = read_json(results_path)
        for classifier_name, classifier_results in baseline_results.items():
            if isinstance(classifier_results, dict) and "test" in classifier_results:
                combined_results[f"{tier_name}_{classifier_name}"] = classifier_results

    for architecture in CNN_ARCHITECTURES:
        combined_results[f"{architecture}_argmax"] = cnn_scores(
            read_json(f"results/{architecture}/results_argmax.json"), "argmax"
        )
        thresholded_metrics = read_json(f"results/{architecture}/results.json")
        combined_results[f"{architecture}_melanoma_threshold"] = cnn_scores(
            thresholded_metrics,
            f"mel if P(mel) >= {thresholded_metrics['melanoma_threshold']}, "
            "else the top other class",
        )

    output_path = REPO_DIR / "results/all_results.json"
    output_path.write_text(json.dumps(combined_results, indent=2))
    for model_name, model_results in combined_results.items():
        if model_name != "_comment":
            test_scores = model_results["test"]
            print(
                f"{model_name:34s}"
                + "  ".join(f"{test_scores[name]:.3f}" for name in TEST_METRIC_NAMES)
            )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
