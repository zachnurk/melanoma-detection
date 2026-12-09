"""Bar chart comparing every model's test scores, from results/all_results.json.

uv run src/scripts/plot_model_comparison.py

One panel per metric (macro F1, balanced accuracy, melanoma recall), one bar per
model. Gray bars are baselines, blue is ResNet-50, orange is EfficientNet-B0.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO_DIR = Path(__file__).resolve().parents[2]
METRIC_TITLES = {
    "macro_f1": "Macro F1",
    "balanced_accuracy": "Balanced accuracy",
    "melanoma_recall": "Melanoma recall",
}
FAMILY_COLORS = {
    "baseline": "#9aa0a6",
    "resnet50": "#2a78d6",
    "efficientnet_b0": "#eb6834",
}
FAMILY_LABELS = {
    "baseline": "Baselines",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
}
READABLE_MODEL_NAMES = {
    "majority": "Majority (nv)",
    "tier1_metadata_logistic_regression": "T1 metadata: log. reg.",
    "tier1_metadata_knn": "T1 metadata: k-NN",
    "tier1_metadata_decision_tree": "T1 metadata: tree",
    "tier2_abcd_logistic_regression": "T2 ABCD: log. reg.",
    "tier2_abcd_knn": "T2 ABCD: k-NN",
    "tier2_abcd_decision_tree": "T2 ABCD: tree",
    "resnet50_argmax": "ResNet-50 argmax",
    "resnet50_melanoma_threshold": "ResNet-50 t = 0.20",
    "efficientnet_b0_argmax": "EfficientNet-B0 argmax",
    "efficientnet_b0_melanoma_threshold": "EfficientNet-B0 t = 0.20",
}


def model_family(model_key):
    """baseline, resnet50, or efficientnet_b0."""
    for cnn_name in ("resnet50", "efficientnet_b0"):
        if model_key.startswith(cnn_name):
            return cnn_name
    return "baseline"


def main():
    """Reads all_results.json and saves the three-panel bar chart."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--results", type=Path, default=REPO_DIR / "results/all_results.json"
    )
    argument_parser.add_argument(
        "--out",
        type=Path,
        default=REPO_DIR / "results/visuals/model_comparison.png",
    )
    command_line_arguments = argument_parser.parse_args()

    all_results = json.loads(command_line_arguments.results.read_text())
    model_keys = [key for key in all_results if key != "_comment"]
    # first model on top
    bar_positions = range(len(model_keys) - 1, -1, -1)
    bar_colors = [FAMILY_COLORS[model_family(key)] for key in model_keys]

    figure, metric_axes_list = plt.subplots(
        1, len(METRIC_TITLES), figsize=(14, 5.5), sharey=True
    )
    for metric_axes, (metric_name, metric_title) in zip(
        metric_axes_list, METRIC_TITLES.items(), strict=True
    ):
        metric_values = [all_results[key]["test"][metric_name] for key in model_keys]
        metric_axes.barh(
            bar_positions,
            metric_values,
            height=0.72,
            color=bar_colors,
            edgecolor="white",
            linewidth=2,
        )
        for bar_position, metric_value in zip(
            bar_positions, metric_values, strict=True
        ):
            metric_axes.text(
                metric_value + 0.012,
                bar_position,
                f"{metric_value:.3f}",
                va="center",
                fontsize=8.5,
                color="#3c4043",
            )
        metric_axes.set_xlim(0, 1)
        metric_axes.set_title(metric_title, loc="left", fontsize=12)
        metric_axes.grid(axis="x", alpha=0.25)
        metric_axes.set_axisbelow(True)
        metric_axes.tick_params(length=0)
        for spine_name in ("top", "right", "bottom"):
            metric_axes.spines[spine_name].set_visible(False)

    metric_axes_list[0].set_yticks(
        list(bar_positions),
        [READABLE_MODEL_NAMES.get(key, key) for key in model_keys],
        fontsize=9.5,
    )
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=family_color)
        for family_color in FAMILY_COLORS.values()
    ]
    figure.legend(
        legend_handles,
        FAMILY_LABELS.values(),
        loc="upper center",
        ncol=len(FAMILY_COLORS),
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
    )
    figure.suptitle(
        "Test set scores by model (n = 1504 images)", x=0.01, y=1.1, ha="left"
    )

    figure.tight_layout()
    figure.savefig(command_line_arguments.out, dpi=200, bbox_inches="tight")
    print(f"wrote {command_line_arguments.out}")


if __name__ == "__main__":
    main()
