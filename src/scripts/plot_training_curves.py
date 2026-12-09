"""Plots train loss and val macro F1 per epoch from a run's metrics.json.

uv run src/scripts/plot_training_curves.py
uv run src/scripts/plot_training_curves.py \
    --metrics results/efficientnet_b0/metrics.json \
    --out results/visuals/efficientnet_b0_training_curves.png

The x axis is the global epoch: head epochs first, then fine-tune epochs.
A dashed line marks where fine-tuning starts.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO_DIR = Path(__file__).resolve().parents[2]


def main():
    """Reads epoch_history from metrics.json and saves the two-panel figure."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--metrics", type=Path, default=REPO_DIR / "results/resnet50/metrics.json"
    )
    argument_parser.add_argument(
        "--out",
        type=Path,
        default=REPO_DIR / "results/visuals/resnet50_training_curves.png",
    )
    command_line_arguments = argument_parser.parse_args()

    epoch_history = json.loads(command_line_arguments.metrics.read_text())[
        "epoch_history"
    ]
    global_epochs = range(1, len(epoch_history) + 1)
    train_losses = [epoch_record["train_loss"] for epoch_record in epoch_history]
    val_macro_f1s = [epoch_record["val_macro_f1"] for epoch_record in epoch_history]
    head_epoch_count = sum(
        epoch_record["stage"] == "head" for epoch_record in epoch_history
    )

    figure, (loss_axes, f1_axes) = plt.subplots(1, 2, figsize=(11, 4))
    for panel_axes, panel_values, panel_label in (
        (loss_axes, train_losses, "Train loss"),
        (f1_axes, val_macro_f1s, "Val macro F1"),
    ):
        panel_axes.plot(global_epochs, panel_values, marker="o", color="#3987e5")
        panel_axes.axvline(
            head_epoch_count + 0.5,
            color="#4a4a4a",
            linestyle="--",
            linewidth=1,
            label="Fine-tuning starts",
        )
        panel_axes.set_xlabel("Epoch")
        panel_axes.set_ylabel(panel_label)
        panel_axes.set_title(panel_label, loc="left")
        panel_axes.set_xticks(global_epochs)
        panel_axes.grid(alpha=0.3)
        for spine_name in ("top", "right"):
            panel_axes.spines[spine_name].set_visible(False)
    loss_axes.legend(frameon=False)

    figure.tight_layout()
    figure.savefig(command_line_arguments.out, dpi=200, bbox_inches="tight")
    print(f"wrote {command_line_arguments.out}")


if __name__ == "__main__":
    main()
