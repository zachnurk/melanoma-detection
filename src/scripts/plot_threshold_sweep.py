"""Line chart of the melanoma threshold trade-off, from a threshold sweep CSV.

uv run src/scripts/plot_threshold_sweep.py

Two panels (val, test) of melanoma recall, melanoma precision, and macro F1 against
the threshold t (predict mel when P(mel) >= t). t was picked on val; the test panel
shows how that choice held up. A dashed line marks the chosen t.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))  # so config imports like in train.py

import config

REPO_DIR = SRC_DIR.parent
SWEEP_METRICS = {
    "mel_recall": ("Melanoma recall", "#2a78d6"),
    "mel_precision": ("Melanoma precision", "#eb6834"),
    "macro_f1": ("Macro F1", "#1baf7a"),
}


def main():
    """Reads the sweep CSV and saves the val and test panels."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--sweep",
        type=Path,
        default=REPO_DIR / "results/resnet50/melanoma_threshold_sweep.csv",
    )
    argument_parser.add_argument(
        "--out",
        type=Path,
        default=REPO_DIR / "results/visuals/resnet50_threshold_sweep.png",
    )
    command_line_arguments = argument_parser.parse_args()
    sweep_table = pd.read_csv(command_line_arguments.sweep)

    figure, split_axes_list = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for split_axes, split_name in zip(split_axes_list, ("val", "test"), strict=True):
        for metric_suffix, (metric_label, metric_color) in SWEEP_METRICS.items():
            metric_values = sweep_table[f"{split_name}_{metric_suffix}"]
            split_axes.plot(
                sweep_table["threshold"],
                metric_values,
                color=metric_color,
                linewidth=2,
                marker="o",
                markersize=5,
                label=metric_label,
            )
        # direct labels at the right end of each line, pushed apart so none overlap
        end_points = sorted(
            (sweep_table[f"{split_name}_{metric_suffix}"].iloc[-1], metric_label)
            for metric_suffix, (metric_label, _) in SWEEP_METRICS.items()
        )
        previous_label_y = -1.0
        for end_value, metric_label in end_points:
            label_y = max(end_value, previous_label_y + 0.05)
            split_axes.annotate(
                metric_label,
                (sweep_table["threshold"].iloc[-1], end_value),
                xytext=(sweep_table["threshold"].iloc[-1] + 0.015, label_y),
                va="center",
                fontsize=9,
                color="#3c4043",
            )
            previous_label_y = label_y
        split_axes.axvline(
            config.MELANOMA_THRESHOLD, color="#5f6368", linestyle="--", linewidth=1
        )
        split_axes.text(
            config.MELANOMA_THRESHOLD + 0.006,
            0.92,
            f"chosen t = {config.MELANOMA_THRESHOLD:.2f}",
            fontsize=9,
            color="#3c4043",
        )
        split_axes.set_title(
            f"{split_name.capitalize()} split", loc="left", fontsize=12
        )
        split_axes.set_xlabel("Melanoma threshold t (predict mel if P(mel) >= t)")
        split_axes.set_xlim(0.03, 0.62)
        split_axes.set_ylim(0, 1)
        split_axes.grid(alpha=0.25)
        for spine_name in ("top", "right"):
            split_axes.spines[spine_name].set_visible(False)
    split_axes_list[0].set_ylabel("Score")
    split_axes_list[0].legend(frameon=False, loc="lower left", fontsize=9)
    figure.suptitle(
        "ResNet-50: lowering t catches more melanomas, macro F1 barely moves",
        x=0.01,
        ha="left",
    )

    figure.tight_layout()
    figure.savefig(command_line_arguments.out, dpi=200, bbox_inches="tight")
    print(f"wrote {command_line_arguments.out}")


if __name__ == "__main__":
    main()
