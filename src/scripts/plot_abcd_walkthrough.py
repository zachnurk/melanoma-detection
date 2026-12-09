"""Walks through how the tier 2 ABCD features are measured, step by step, on one
test melanoma and one test nevus.

uv run src/scripts/plot_abcd_walkthrough.py

Each row: photo, Otsu segmentation, A (mirror mismatch), B (outline), C (lesion vs
skin color), D (major axis). Examples are typical, not cherry-picked: the mid-sized
test lesion whose asymmetry is closest to its class median. Needs data/raw/ with
abcd_features.csv (from src/baselines/abcd_features.py).
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR / "baselines"))

from abcd_features import (
    MEASURE_SIZE,
    align_to_main_axes,
    measure_abcd,
    otsu_threshold,
    segment_lesion,
)

REPO_DIR = SRC_DIR.parent
EXAMPLE_DIAGNOSES = {"mel": "Melanoma", "nv": "Melanocytic nevus (benign)"}
OUTLINE_COLOR = "#eb6834"
AXIS_COLOR = "#2a78d6"
OVERLAP_GRAY = np.array([0.6, 0.63, 0.65])
MISMATCH_ORANGE = np.array([0.92, 0.41, 0.2])


def pick_typical_example(feature_table, diagnosis):
    """Mid-sized test lesion whose asymmetry is closest to its class median."""
    candidate_rows = feature_table[
        (feature_table["dx"] == diagnosis)
        & (feature_table["split"] == "test")
        & feature_table["area_share"].between(0.1, 0.35)
    ]
    median_asymmetry = candidate_rows["asymmetry_major"].median()
    closest_row_index = (
        (candidate_rows["asymmetry_major"] - median_asymmetry).abs().idxmin()
    )
    return candidate_rows.loc[closest_row_index, "image_id"]


def mirror_mismatch_picture(aligned_mask):
    """RGB picture of the aligned lesion over its worse mirror: orange = no match."""
    mismatch_by_axis = [
        aligned_mask ^ np.flip(aligned_mask, axis=flip_axis) for flip_axis in (0, 1)
    ]
    worse_mismatch = max(mismatch_by_axis, key=np.sum)
    mismatch_picture = np.ones((*aligned_mask.shape, 3))
    mismatch_picture[aligned_mask & ~worse_mismatch] = OVERLAP_GRAY
    mismatch_picture[worse_mismatch] = MISMATCH_ORANGE
    shape_rows, shape_columns = np.nonzero(aligned_mask | worse_mismatch)
    return mismatch_picture[
        shape_rows.min() - 8 : shape_rows.max() + 8,
        shape_columns.min() - 8 : shape_columns.max() + 8,
    ]


def draw_example_row(row_axes, image_path, diagnosis_name):
    """Fills one row of six panels for one image, and returns its ABCD values."""
    rgb_pixels = np.asarray(
        Image.open(image_path).convert("RGB").resize((MEASURE_SIZE, MEASURE_SIZE))
    )
    gray_pixels = rgb_pixels.mean(axis=2).astype(np.uint8)
    lesion_mask = segment_lesion(gray_pixels)
    abcd_values = measure_abcd(image_path)
    aligned_mask, axis_variances, axis_directions = align_to_main_axes(lesion_mask)
    (
        photo_axes,
        segment_axes,
        asymmetry_axes,
        border_axes,
        color_axes,
        diameter_axes,
    ) = row_axes

    photo_axes.imshow(rgb_pixels)
    photo_axes.set_title(f"{diagnosis_name}\n{image_path.stem}", fontsize=10)

    segment_axes.imshow(gray_pixels, cmap="gray")
    segment_axes.contour(lesion_mask, levels=[0.5], colors=OUTLINE_COLOR)
    segment_axes.set_title(
        f"Segment: gray <= Otsu level {otsu_threshold(gray_pixels)},\n"
        "keep the big dark blob near the center",
        fontsize=9,
    )

    asymmetry_axes.imshow(mirror_mismatch_picture(aligned_mask))
    asymmetry_axes.set_title(
        f"A: asymmetry = {abcd_values['asymmetry_major']:.2f}\n"
        "rotate, flip; orange = no mirror match",
        fontsize=9,
    )

    # same boundary pixels abcd_features.py counts as the perimeter
    lesion_outline = lesion_mask & ~ndimage.binary_erosion(lesion_mask)
    border_axes.imshow(
        np.where(lesion_mask, 0.85, 1.0) - 0.85 * lesion_outline,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    border_axes.set_title(
        f"B: border = {abcd_values['border_irregularity']:.2f}\n"
        "perimeter² / (4π area), circle = 1",
        fontsize=9,
    )

    lesion_mean_color = rgb_pixels[lesion_mask].mean(axis=0) / 255
    skin_mean_color = rgb_pixels[~lesion_mask].mean(axis=0) / 255
    color_axes.imshow(np.stack([[lesion_mean_color, skin_mean_color]]))
    for swatch_index, swatch_name in enumerate(("lesion", "skin")):
        color_axes.text(
            swatch_index, 0.42, swatch_name, ha="center", fontsize=9, color="white"
        )
    color_spread = np.mean([abcd_values[f"color_{channel}_std"] for channel in "rgb"])
    color_axes.set_title(
        f"C: mean colors; spread inside\nlesion = {color_spread:.0f} levels",
        fontsize=9,
    )

    diameter_axes.imshow(rgb_pixels)
    lesion_center = np.array(np.nonzero(lesion_mask)).mean(axis=1)
    major_axis_half_length = 2 * np.sqrt(axis_variances[-1])
    axis_end_points = np.array(
        [
            lesion_center - major_axis_half_length * axis_directions[:, 1],
            lesion_center + major_axis_half_length * axis_directions[:, 1],
        ]
    )
    diameter_axes.plot(
        axis_end_points[:, 1], axis_end_points[:, 0], color=AXIS_COLOR, linewidth=3
    )
    diameter_axes.contour(lesion_mask, levels=[0.5], colors=OUTLINE_COLOR)
    diameter_axes.set_title(
        f"D: diameter = {abcd_values['diameter_pixels']:.0f} px\n"
        f"(major axis), area = {abcd_values['area_share']:.0%} of image",
        fontsize=9,
    )
    for panel_axes in row_axes:
        panel_axes.set_xticks([])
        panel_axes.set_yticks([])
        for axes_spine in panel_axes.spines.values():
            axes_spine.set_visible(False)
    return abcd_values


def main():
    """Picks one typical melanoma and nevus and saves the walkthrough figure."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    argument_parser.add_argument(
        "--out", type=Path, default=REPO_DIR / "results/visuals/abcd_walkthrough.png"
    )
    command_line_arguments = argument_parser.parse_args()
    feature_table = pd.read_csv(REPO_DIR / "data/split.csv").merge(
        pd.read_csv(command_line_arguments.data_dir / "abcd_features.csv"),
        on="image_id",
    )

    figure, example_axes_grid = plt.subplots(
        len(EXAMPLE_DIAGNOSES), 6, figsize=(17, 7.6)
    )
    for row_axes, (diagnosis, diagnosis_name) in zip(
        example_axes_grid, EXAMPLE_DIAGNOSES.items(), strict=True
    ):
        image_id = pick_typical_example(feature_table, diagnosis)
        image_path = next(command_line_arguments.data_dir.glob(f"*/{image_id}.jpg"))
        abcd_values = draw_example_row(row_axes, image_path, diagnosis_name)
        cached_values = feature_table.set_index("image_id").loc[image_id]
        print(
            image_id,
            "asymmetry",
            f"{abcd_values['asymmetry_major']:.4f}",
            "cached",
            f"{cached_values['asymmetry_major']:.4f}",
        )
    figure.suptitle(
        "How the tier 2 baseline turns a photo into ABCD numbers "
        "(typical test images, measured at 256 x 256)",
        x=0.01,
        ha="left",
    )
    figure.tight_layout()
    figure.savefig(command_line_arguments.out, dpi=200, bbox_inches="tight")
    print(f"wrote {command_line_arguments.out}")


if __name__ == "__main__":
    main()
