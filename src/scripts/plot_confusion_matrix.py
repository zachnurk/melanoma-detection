"""Draws the test-set confusion matrix from a run's metrics.json as a heatmap PNG.

uv run src/scripts/plot_confusion_matrix.py
uv run src/scripts/plot_confusion_matrix.py --metrics results/resnet50/results.json --out results/visuals/resnet50_t020_confusion_matrix.png --compare-to results/resnet50/metrics.json
uv run src/scripts/plot_confusion_matrix.py --metrics results/efficientnet_b0/metrics.json --out results/visuals/efficientnet_b0_confusion_matrix.png

Cell color is the share of each true class (row percent, so rare classes are as readable as nv).
Each cell is labeled with that percent and the raw image count. Outlined diagonal cells are correct predictions.
An asterisk marks cancerous or precancerous diagnoses.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

REPO_DIR = Path(__file__).resolve().parents[2]

DIAGNOSIS_FULL_NAMES = {
    "akiec": "Actinic keratosis",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

CANCEROUS_DIAGNOSES = {"akiec", "bcc", "mel"}

SEQUENTIAL_BLUE_COLORMAP = LinearSegmentedColormap.from_list(
    "sequential_blue", ["#f7fafe", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"]
)


def main():
    """Reads the confusion matrix from metrics.json and saves the heatmap."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--metrics", type=Path, default=REPO_DIR / "results/resnet50/metrics.json")
    argument_parser.add_argument("--out", type=Path, default=REPO_DIR / "results/visuals/resnet50_confusion_matrix.png")
    argument_parser.add_argument(
        "--compare-to", type=Path,
        help="another run's metrics.json; each cell then shows its count change from that run",
    )
    command_line_arguments = argument_parser.parse_args()

    run_metrics = json.loads(command_line_arguments.metrics.read_text())
    class_names = run_metrics["class_names"]
    confusion_counts = np.array(run_metrics["confusion_matrix"])
    count_changes = None
    if command_line_arguments.compare_to:
        compared_metrics = json.loads(command_line_arguments.compare_to.read_text())
        count_changes = confusion_counts - np.array(compared_metrics["confusion_matrix"])
        compared_threshold = compared_metrics.get("melanoma_threshold")
        compared_rule = f"mel if P(mel) >= {compared_threshold:.2f}" if compared_threshold else "plain argmax"
    row_share_of_true_class = confusion_counts / confusion_counts.sum(axis=1, keepdims=True)
    axis_labels = [
        f"{DIAGNOSIS_FULL_NAMES.get(class_name, class_name)}{'*' if class_name in CANCEROUS_DIAGNOSES else ''}\n({class_name})"
        for class_name in class_names
    ]

    melanoma_threshold = run_metrics.get("melanoma_threshold")
    prediction_rule = f"mel if P(mel) >= {melanoma_threshold:.2f}" if melanoma_threshold else "argmax"
    figure, heatmap_axes = plt.subplots(figsize=(9, 7.5))
    heatmap_image = heatmap_axes.imshow(row_share_of_true_class, cmap=SEQUENTIAL_BLUE_COLORMAP, vmin=0, vmax=1)

    for true_class_index in range(len(class_names)):
        for predicted_class_index in range(len(class_names)):
            cell_share = row_share_of_true_class[true_class_index, predicted_class_index]
            cell_count = confusion_counts[true_class_index, predicted_class_index]
            cell_text = f"{cell_share:.0%}\n{cell_count}"
            if count_changes is not None and count_changes[true_class_index, predicted_class_index]:
                cell_change = count_changes[true_class_index, predicted_class_index]
                cell_text += f" {'▲' if cell_change > 0 else '▼'}{abs(cell_change)}"
            heatmap_axes.text(
                predicted_class_index, true_class_index, cell_text,
                ha="center", va="center", fontsize=9,
                color="white" if cell_share > 0.5 else "#1f1f1f",
            )

    for diagonal_index in range(len(class_names)):
        heatmap_axes.add_patch(Rectangle(
            (diagonal_index - 0.5, diagonal_index - 0.5), 1, 1,
            fill=False, edgecolor="#1f1f1f", linewidth=2.5,
        ))
    heatmap_axes.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor="#1f1f1f", linewidth=2.5, label="Correct prediction"))
    heatmap_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False, fontsize=9)
    cancer_footnote = figure.text(
        0.5, 0,
        "* Cancerous or precancerous. Melanoma and basal cell carcinoma are malignant;\n"
        "akiec includes Bowen's disease (in situ carcinoma)."
        + (f"\n▲/▼ = image count up or down vs {compared_rule}" if count_changes is not None else ""),
        ha="center", va="top", fontsize=9, color="#4a4a4a",
    )

    heatmap_axes.set_xticks(range(len(class_names)), axis_labels, rotation=40, ha="right", fontsize=9)
    heatmap_axes.set_yticks(range(len(class_names)), axis_labels, fontsize=9)
    heatmap_axes.set_xlabel("Predicted diagnosis")
    heatmap_axes.set_ylabel("True diagnosis")
    heatmap_axes.set_title(
        f"ResNet-50 test set confusion matrix, {prediction_rule} "
        f"(n={confusion_counts.sum()}, "
        f"macro F1 {run_metrics['macro_f1']:.3f})",
        fontsize=12, loc="left",
    )
    heatmap_axes.tick_params(length=0)
    for axes_spine in heatmap_axes.spines.values():
        axes_spine.set_visible(False)
    colorbar = figure.colorbar(heatmap_image, ax=heatmap_axes, fraction=0.04, pad=0.02, format=lambda share, _: f"{share:.0%}")
    colorbar.set_label("Share of true class (row %)")
    colorbar.outline.set_visible(False)

    figure.tight_layout()
    figure.savefig(command_line_arguments.out, dpi=200, bbox_inches="tight", bbox_extra_artists=[cancer_footnote])
    print(f"wrote {command_line_arguments.out}")


if __name__ == "__main__":
    main()
