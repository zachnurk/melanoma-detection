"""Grad-CAM grid for 8 test images: each original next to its melanoma heatmap.

uv run src/scripts/plot_grad_cam.py
uv run src/scripts/plot_grad_cam.py --model models/best_resnet50_model.pt --out grid.png

Uses the test-time rule from config.MELANOMA_THRESHOLD. Picks the 4 caught melanomas
with the highest P(mel), the 2 missed melanomas with the lowest P(mel), and the 2
false alarms (not mel, called mel) with the highest P(mel). The heatmap is for the
predicted class: red is the evidence behind the model's call. For misses that class
is not mel, since a mel heatmap at P(mel) near 0 is only noise.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))  # so config and training/ import like in train.py

import config
from training.data import CLASS_NAMES, load_image_metadata, make_loaders
from training.metrics import (
    MELANOMA_CLASS_INDEX,
    predict_class_probabilities,
    predict_with_melanoma_threshold,
)
from training.model import load_trained_model, pick_compute_device

CAUGHT_MELANOMA_COUNT = 4
MISSED_MELANOMA_COUNT = 2
FALSE_ALARM_COUNT = 2


def pick_example_rows(true_labels, predicted_labels, melanoma_probabilities):
    """Returns [(test row index, group name)] for the 8 images in the grid."""
    is_true_melanoma = true_labels == MELANOMA_CLASS_INDEX
    is_predicted_melanoma = predicted_labels == MELANOMA_CLASS_INDEX
    rows_by_mel_probability = np.argsort(-melanoma_probabilities)  # high to low
    caught_rows = [
        row
        for row in rows_by_mel_probability
        if is_true_melanoma[row] and is_predicted_melanoma[row]
    ][:CAUGHT_MELANOMA_COUNT]
    missed_rows = [
        row
        for row in rows_by_mel_probability[::-1]
        if is_true_melanoma[row] and not is_predicted_melanoma[row]
    ][:MISSED_MELANOMA_COUNT]
    false_alarm_rows = [
        row
        for row in rows_by_mel_probability
        if is_predicted_melanoma[row] and not is_true_melanoma[row]
    ][:FALSE_ALARM_COUNT]
    return (
        [(row, "Caught melanoma") for row in caught_rows]
        + [(row, "Missed melanoma") for row in missed_rows]
        + [(row, "False alarm") for row in false_alarm_rows]
    )


def main():
    """Scores the test split, picks the 8 images, and saves the Grad-CAM grid."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--model", type=Path, default=SRC_DIR.parent / "models/best_resnet50_model.pt"
    )
    argument_parser.add_argument(
        "--data-dir", type=Path, default=SRC_DIR.parent / "data/raw"
    )
    argument_parser.add_argument(
        "--out", type=Path, default=SRC_DIR.parent / "results/visuals/resnet50_grad_cam.png"
    )
    command_line_arguments = argument_parser.parse_args()

    image_metadata = load_image_metadata(
        command_line_arguments.data_dir, SRC_DIR.parent / "data/split.csv"
    )
    test_loader = make_loaders(image_metadata, config.BATCH_SIZE, 4)["test"]
    compute_device = pick_compute_device()
    model = load_trained_model(command_line_arguments.model, compute_device)

    true_labels, class_probabilities = predict_class_probabilities(
        model, test_loader, compute_device
    )
    predicted_labels = predict_with_melanoma_threshold(
        class_probabilities, config.MELANOMA_THRESHOLD
    )
    example_rows = pick_example_rows(
        true_labels, predicted_labels, class_probabilities[:, MELANOMA_CLASS_INDEX]
    )

    # Last bottleneck block of ResNet-50: the final 7x7 feature map before pooling.
    grad_cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    test_dataset = test_loader.dataset

    figure, axes_grid = plt.subplots(4, 4, figsize=(12, 13))
    for example_number, (test_row, group_name) in enumerate(example_rows):
        image_tensor, _ = test_dataset[test_row]
        heatmap = grad_cam(
            input_tensor=image_tensor.unsqueeze(0).to(compute_device),
            targets=[ClassifierOutputTarget(int(predicted_labels[test_row]))],
        )[0]
        original_image = Image.open(test_dataset.image_paths[test_row]).convert("RGB")
        original_pixels = (
            np.asarray(original_image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
            / 255.0
        )
        overlay_pixels = show_cam_on_image(
            original_pixels.astype(np.float32), heatmap, use_rgb=True
        )

        grid_row, grid_column = divmod(example_number, 2)
        original_axes = axes_grid[grid_row, grid_column * 2]
        overlay_axes = axes_grid[grid_row, grid_column * 2 + 1]
        original_axes.imshow(original_pixels)
        overlay_axes.imshow(overlay_pixels)
        true_name = CLASS_NAMES[true_labels[test_row]]
        predicted_name = CLASS_NAMES[predicted_labels[test_row]]
        original_axes.set_title(
            f"{group_name}\ntrue {true_name}, predicted {predicted_name}", fontsize=10
        )
        melanoma_probability = class_probabilities[test_row, MELANOMA_CLASS_INDEX]
        overlay_axes.set_title(
            f"Grad-CAM ({predicted_name})\nP(mel) = {melanoma_probability:.2f}",
            fontsize=10,
        )
        for image_axes in (original_axes, overlay_axes):
            image_axes.axis("off")

    figure.suptitle(
        f"Grad-CAM for the predicted class on test images (mel if P(mel) >= "
        f"{config.MELANOMA_THRESHOLD:.2f})",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(command_line_arguments.out, dpi=150)
    print(f"wrote {command_line_arguments.out}")
    for test_row, group_name in example_rows:
        print(
            group_name,
            test_dataset.image_paths[test_row].stem,
            f"P(mel)={class_probabilities[test_row, MELANOMA_CLASS_INDEX]:.3f}",
        )


if __name__ == "__main__":
    main()
