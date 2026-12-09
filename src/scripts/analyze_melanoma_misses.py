"""Which test melanomas are missed, what is each called, and what do they share?

uv run src/scripts/analyze_melanoma_misses.py

Uses the test-time rule from config.MELANOMA_THRESHOLD. Writes one Markdown report
with these tables:
1. Where misses go: the predicted class for every missed melanoma.
2. Image traits: brightness, contrast, and lesion darkness, caught vs missed.
3. Miss rate by age range (10-year bands), sex, and body site.
All test melanomas are dx_type histo, so dx_type is left out.
The test split has only 168 melanomas, so treat small groups as hints, not findings.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import mannwhitneyu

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

IMAGE_TRAIT_DESCRIPTIONS = {
    "brightness": "mean gray level of the whole image (0 black, 255 white)",
    "contrast": "standard deviation of gray levels (higher = more contrast)",
    "lesion_darkness": "mean gray of the darkest 20% of pixels (lower = darker)",
    "lesion_skin_gap": "mean gray of the brighter half minus the darkest 20%",
}


def measure_image_traits(image_path):
    """Simple gray-level traits of one image, at the model's input size."""
    gray_pixels = np.asarray(
        Image.open(image_path)
        .convert("L")
        .resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        dtype=np.float64,
    ).ravel()
    # ponytail: darkest 20% stands in for the lesion and the brighter half for skin,
    # no segmentation. Use HAM10000 lesion masks if this needs to be exact.
    darkest_fifth_cutoff, median_gray = np.percentile(gray_pixels, [20, 50])
    lesion_darkness = gray_pixels[gray_pixels <= darkest_fifth_cutoff].mean()
    skin_brightness = gray_pixels[gray_pixels >= median_gray].mean()
    return {
        "brightness": gray_pixels.mean(),
        "contrast": gray_pixels.std(),
        "lesion_darkness": lesion_darkness,
        "lesion_skin_gap": skin_brightness - lesion_darkness,
    }


def markdown_table(table_rows):
    """A list of dicts as a Markdown table (pandas.to_markdown needs tabulate)."""
    column_names = list(table_rows[0])
    table_lines = [
        "| " + " | ".join(column_names) + " |",
        "|" + "---|" * len(column_names),
    ]
    for table_row in table_rows:
        table_lines.append(
            "| " + " | ".join(str(table_row[name]) for name in column_names) + " |"
        )
    return "\n".join(table_lines)


def compare_caught_and_missed(melanoma_rows, column_name):
    """Medians for caught vs missed, plus a two-sided Mann-Whitney U p-value."""
    caught_values = melanoma_rows.loc[~melanoma_rows["missed"], column_name].dropna()
    missed_values = melanoma_rows.loc[melanoma_rows["missed"], column_name].dropna()
    mann_whitney_p_value = mannwhitneyu(caught_values, missed_values).pvalue
    return {
        "trait": column_name,
        "caught median": f"{caught_values.median():.1f}",
        "missed median": f"{missed_values.median():.1f}",
        "p-value": (
            "<0.001" if mann_whitney_p_value < 0.001 else f"{mann_whitney_p_value:.3f}"
        ),
    }


def miss_rate_by_group(melanoma_rows, column_name):
    """Count, misses, and miss rate per value of one column, highest miss rate first."""
    group_rows = []
    for group_value, rows_in_group in melanoma_rows.groupby(column_name):
        group_rows.append(
            {
                column_name: group_value,
                "melanomas": len(rows_in_group),
                "missed": int(rows_in_group["missed"].sum()),
                "miss rate": f"{rows_in_group['missed'].mean():.0%}",
            }
        )
    return sorted(
        group_rows,
        key=lambda group_row: (
            -group_row["missed"] / group_row["melanomas"],
            -group_row["melanomas"],
        ),
    )


def main():
    """Scores the test split, then builds and writes the miss report."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--model", type=Path, default=SRC_DIR.parent / "models/best_resnet50_model.pt"
    )
    argument_parser.add_argument(
        "--data-dir", type=Path, default=SRC_DIR.parent / "data/raw"
    )
    argument_parser.add_argument(
        "--out",
        type=Path,
        default=SRC_DIR.parent / "results/resnet50/melanoma_misses.md",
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

    # The test loader does not shuffle, so its order matches these rows.
    test_rows = image_metadata[image_metadata["split"] == "test"].reset_index(drop=True)
    assert (test_rows["class_index"].to_numpy() == true_labels).all()
    test_rows["predicted"] = [
        CLASS_NAMES[predicted_label]
        for predicted_label in predict_with_melanoma_threshold(
            class_probabilities, config.MELANOMA_THRESHOLD
        )
    ]
    test_rows["p_mel"] = class_probabilities[:, MELANOMA_CLASS_INDEX]

    ham_metadata = pd.read_csv(
        command_line_arguments.data_dir / "HAM10000_metadata.csv",
        usecols=["image_id", "age", "sex", "localization"],
    )
    melanoma_rows = test_rows[test_rows["dx"] == "mel"].merge(
        ham_metadata, on="image_id"
    )
    melanoma_rows["missed"] = melanoma_rows["predicted"] != "mel"
    image_trait_rows = [
        measure_image_traits(image_path) for image_path in melanoma_rows["image_path"]
    ]
    melanoma_rows = melanoma_rows.join(pd.DataFrame(image_trait_rows))
    melanoma_rows["age range"] = [
        "unknown"
        if pd.isna(age)
        else f"{int(age // 10 * 10)}-{int(age // 10 * 10) + 9}"
        for age in melanoma_rows["age"]
    ]

    missed_count = int(melanoma_rows["missed"].sum())
    melanoma_count = len(melanoma_rows)
    missed_called_as = melanoma_rows.loc[
        melanoma_rows["missed"], "predicted"
    ].value_counts()
    where_misses_go_rows = [
        {
            "called instead": called_class,
            "count": int(called_count),
            "share of misses": f"{called_count / missed_count:.0%}",
        }
        for called_class, called_count in missed_called_as.items()
    ]

    report_sections = [
        "# Missed melanomas on the test split",
        (
            f"Rule: mel if P(mel) >= {config.MELANOMA_THRESHOLD:.2f}. "
            f"{missed_count} of {melanoma_count} test melanomas missed "
            f"(recall {1 - missed_count / melanoma_count:.3f}). Made by "
            "`src/scripts/analyze_melanoma_misses.py`."
        ),
        "## 1. Where misses go",
        markdown_table(where_misses_go_rows),
        "## 2. Image traits (caught vs missed)",
        (
            "Gray levels at 224x224. p-value: two-sided Mann-Whitney U. Lesion traits "
            "are rough proxies (darkest 20% of pixels), not a segmentation."
        ),
        markdown_table(
            [
                compare_caught_and_missed(melanoma_rows, trait_name)
                for trait_name in IMAGE_TRAIT_DESCRIPTIONS
            ]
        ),
        "\n".join(
            f"- `{trait_name}`: {trait_description}"
            for trait_name, trait_description in IMAGE_TRAIT_DESCRIPTIONS.items()
        ),
        "## 3. Miss rate by age range",
        markdown_table(miss_rate_by_group(melanoma_rows, "age range")),
    ]
    for column_name, section_title in (
        ("sex", "4. Miss rate by sex"),
        ("localization", "5. Miss rate by body site"),
    ):
        report_sections += [
            f"## {section_title}",
            markdown_table(miss_rate_by_group(melanoma_rows, column_name)),
        ]

    report_text = "\n\n".join(report_sections) + "\n"
    command_line_arguments.out.write_text(report_text)
    print(report_text)
    print(f"wrote {command_line_arguments.out}")


if __name__ == "__main__":
    main()
