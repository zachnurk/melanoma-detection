"""Checks the ABCD measurements on drawn shapes with known answers.

uv run src/test/test_abcd_features.py
"""

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
from abcd_features import measure_abcd

row_grid, column_grid = np.mgrid[0:256, 0:256] - 128


def measure_shape(shape_mask):
    """Draws a dark shape on light skin and measures it."""
    gray_image = np.where(shape_mask, 60, 200).astype(np.uint8)
    image_bytes = io.BytesIO()
    Image.fromarray(np.stack([gray_image] * 3, axis=2)).save(image_bytes, "PNG")
    return measure_abcd(image_bytes)


for tilt_degrees in (0, 30, 70, -45):
    tilt_radians = np.radians(tilt_degrees)
    along_axis = column_grid * np.cos(tilt_radians) + row_grid * np.sin(tilt_radians)
    across_axis = -column_grid * np.sin(tilt_radians) + row_grid * np.cos(tilt_radians)
    ellipse_features = measure_shape(
        (along_axis / 80) ** 2 + (across_axis / 40) ** 2 < 1
    )
    assert ellipse_features["asymmetry_major"] < 0.05, (tilt_degrees, ellipse_features)
    assert ellipse_features["border_irregularity"] < 1.1, (
        tilt_degrees,
        ellipse_features,
    )
    assert abs(ellipse_features["diameter_pixels"] - 160) < 3, ellipse_features

bump_mask = ((column_grid - 60) ** 2 + (row_grid - 30) ** 2) < 30**2
lopsided_features = measure_shape(
    ((column_grid / 80) ** 2 + (row_grid / 40) ** 2 < 1) | bump_mask
)
assert lopsided_features["asymmetry_major"] > 0.1, lopsided_features

polar_angle = np.arctan2(row_grid, column_grid)
jagged_features = measure_shape(
    np.hypot(row_grid, column_grid) < 60 + 15 * np.sin(12 * polar_angle)
)
assert jagged_features["border_irregularity"] > 2, jagged_features

print("ABCD shape checks passed")
