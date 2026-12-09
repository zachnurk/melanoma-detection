"""Tier 2 baselines: the dermatology ABCD rule as hand-made image features, fed to
the same three classifiers as metadata.py (logistic regression, k-NN, decision tree).

uv run src/baselines/abcd_features.py --data-dir data/raw

  A  asymmetry: share of the lesion that does not overlap its mirror image,
     across each of its two main axes
  B  border: how jagged the outline is (perimeter^2 / (4 pi area), 1 = circle)
  C  color: mean and spread of R, G, B inside the lesion, and lesion vs skin
  D  diameter: major axis length and area, in pixels at 256 x 256

Same evaluation as metadata.py: 5-fold CV grouped by lesion on train + val, then
one test score. Writes results/baselines/abcd.json and caches the features in
data/raw/abcd_features.csv (gitignored), since measuring 10015 images takes minutes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from metadata import REPO_DIR, cross_validate_and_test
from PIL import Image
from scipy import ndimage

MEASURE_SIZE = 256


def otsu_threshold(gray_pixels):
    """Gray level that best splits pixels into two groups (lesion vs skin)."""
    pixel_counts = np.bincount(gray_pixels.ravel(), minlength=256).astype(float)
    gray_levels = np.arange(256)
    darker_counts = np.cumsum(pixel_counts)
    darker_sums = np.cumsum(pixel_counts * gray_levels)
    brighter_counts = darker_counts[-1] - darker_counts
    with np.errstate(divide="ignore", invalid="ignore"):
        darker_means = darker_sums / darker_counts
        brighter_means = (darker_sums[-1] - darker_sums) / brighter_counts
        between_class_variance = (
            darker_counts * brighter_counts * (darker_means - brighter_means) ** 2
        )
    return int(np.nanargmax(between_class_variance))


def segment_lesion(gray_pixels):
    """Dark pixels at or below Otsu, holes filled, keeping the blob nearest the center.

    ponytail: Otsu + largest central blob, no learned segmentation. Hair, rulers,
    and dark vignette corners can fool it; use the ISIC lesion masks if needed.
    """
    dark_mask = ndimage.binary_opening(
        gray_pixels <= otsu_threshold(gray_pixels), iterations=2
    )
    blob_labels, blob_count = ndimage.label(ndimage.binary_fill_holes(dark_mask))
    if blob_count == 0:
        return None
    blob_indices = np.arange(1, blob_count + 1)
    blob_areas = ndimage.sum(dark_mask, blob_labels, blob_indices)
    blob_centers = np.array(
        ndimage.center_of_mass(dark_mask, blob_labels, blob_indices)
    )
    distance_to_center = np.linalg.norm(blob_centers - MEASURE_SIZE / 2, axis=1)
    # big blobs near the middle win; vignette corners are big but far away
    best_blob_label = blob_indices[np.argmax(blob_areas / (1 + distance_to_center))]
    return blob_labels == best_blob_label


def align_to_main_axes(lesion_mask):
    """Lesion mask rotated so its main axes line up with the grid, then centered.

    Also returns the axis variances and directions (columns, smallest first).
    """
    pixel_rows, pixel_columns = np.nonzero(lesion_mask)
    centered_coordinates = np.stack([pixel_rows, pixel_columns], axis=1) - [
        pixel_rows.mean(),
        pixel_columns.mean(),
    ]
    axis_variances, axis_directions = np.linalg.eigh(np.cov(centered_coordinates.T))
    main_axis_angle = np.degrees(np.arctan2(*axis_directions[:, 1]))
    aligned_mask = ndimage.rotate(
        lesion_mask.astype(np.uint8), main_axis_angle, reshape=True, order=0
    ).astype(bool)
    aligned_center = np.array(ndimage.center_of_mass(aligned_mask))
    aligned_mask = ndimage.shift(
        aligned_mask.astype(np.uint8),
        np.array(aligned_mask.shape) / 2 - aligned_center,
        order=0,
    ).astype(bool)
    return aligned_mask, axis_variances, axis_directions


def measure_abcd(image_path):
    """ABCD features for one image (NaN when no lesion is found)."""
    rgb_pixels = np.asarray(
        Image.open(image_path).convert("RGB").resize((MEASURE_SIZE, MEASURE_SIZE)),
        dtype=np.float64,
    )
    lesion_mask = segment_lesion(rgb_pixels.mean(axis=2).astype(np.uint8))
    if lesion_mask is None or lesion_mask.sum() < 50:
        return {"lesion_found": 0}

    lesion_area = lesion_mask.sum()
    aligned_mask, axis_variances, _ = align_to_main_axes(lesion_mask)
    asymmetry_scores = [
        (aligned_mask ^ np.flip(aligned_mask, axis=flip_axis)).sum() / (2 * lesion_area)
        for flip_axis in (0, 1)
    ]

    # B: boundary pixels stand in for the perimeter
    perimeter = (lesion_mask & ~ndimage.binary_erosion(lesion_mask)).sum()

    # C: color inside the lesion, and how it differs from the surrounding skin
    lesion_colors = rgb_pixels[lesion_mask]
    skin_colors = rgb_pixels[~lesion_mask]
    color_features = {}
    for channel_index, channel_name in enumerate("rgb"):
        color_features[f"color_{channel_name}_mean"] = lesion_colors[
            :, channel_index
        ].mean()
        color_features[f"color_{channel_name}_std"] = lesion_colors[
            :, channel_index
        ].std()
        color_features[f"color_{channel_name}_skin_gap"] = (
            skin_colors[:, channel_index].mean()
            - lesion_colors[:, channel_index].mean()
        )

    return {
        "lesion_found": 1,
        "asymmetry_major": max(asymmetry_scores),
        "asymmetry_minor": min(asymmetry_scores),
        "border_irregularity": perimeter**2 / (4 * np.pi * lesion_area),
        **color_features,
        "diameter_pixels": 4 * np.sqrt(axis_variances[-1]),
        "area_share": lesion_area / MEASURE_SIZE**2,
    }


def load_or_measure_features(split_table, data_dir):
    """Reads the cached feature CSV, or measures every image and writes it."""
    cache_path = data_dir / "abcd_features.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)
    image_path_by_id = {
        image_path.stem: image_path for image_path in data_dir.rglob("*.jpg")
    }
    feature_rows = []
    for image_number, image_id in enumerate(split_table["image_id"], start=1):
        feature_rows.append(
            {"image_id": image_id, **measure_abcd(image_path_by_id[image_id])}
        )
        if image_number % 1000 == 0:
            print(f"measured {image_number}/{len(split_table)}", flush=True)
    feature_table = pd.DataFrame(feature_rows)
    feature_table.to_csv(cache_path, index=False)
    return feature_table


def main():
    """Measures (or loads) ABCD features and runs the three classifiers."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    command_line_arguments = argument_parser.parse_args()

    split_table = pd.read_csv(REPO_DIR / "data/split.csv")
    abcd_table = load_or_measure_features(split_table, command_line_arguments.data_dir)
    feature_table = split_table.merge(abcd_table, on="image_id")
    lesion_found_share = feature_table["lesion_found"].mean()
    print(f"lesion found in {lesion_found_share:.1%} of images", flush=True)

    # Images with no lesion found keep NaN features; the imputer fills the median.
    feature_columns = [
        column_name
        for column_name in abcd_table.columns
        if column_name not in ("image_id", "lesion_found")
    ]
    results_by_classifier = cross_validate_and_test(feature_table, feature_columns, [])
    output_path = REPO_DIR / "results/baselines/abcd.json"
    output_path.write_text(
        json.dumps(
            {
                "_comment": "Computed by src/baselines/abcd_features.py. "
                "Features: hand-made ABCD (asymmetry, border, color, diameter) "
                "from an Otsu lesion mask. cv = 5-fold grouped by lesion on "
                "train + val; test = refit on train + val, scored once.",
                "lesion_found_share": lesion_found_share,
                "features": feature_columns,
                **results_by_classifier,
            },
            indent=2,
        )
    )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
