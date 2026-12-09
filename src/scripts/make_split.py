"""Creates data/split.csv, the one train/val/test split every model uses. Run once, then commit the CSV.

uv run src/scripts/make_split.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_SEED = 422
REPO_DIR = Path(__file__).resolve().parents[2]


# Proposal, Preprocessing: stratified sampling grouped by lesion_id, 70% train, 15% val, 15% test.
def split_by_lesion(image_metadata):
    """70/15/15 train/val/test split, stratified by diagnosis.

    Every image of a lesion lands in the same split, so the model never
    gets tested on a lesion it already saw in training.
    """
    # 20 folds of 5% each: 3 folds for test, 3 for val, 14 for train.
    fold_splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=RANDOM_SEED)
    fold_of_row = np.zeros(len(image_metadata), dtype=int)
    fold_assignments = fold_splitter.split(image_metadata, image_metadata["dx"], image_metadata["lesion_id"])
    for fold_index, (_, fold_row_indices) in enumerate(fold_assignments):
        fold_of_row[fold_row_indices] = fold_index
    split_of_row = np.where(fold_of_row < 3, "test", np.where(fold_of_row < 6, "val", "train"))

    lesion_ids_in_split = {
        split_name: set(image_metadata["lesion_id"][split_of_row == split_name])
        for split_name in ("train", "val", "test")
    }
    assert not lesion_ids_in_split["train"] & lesion_ids_in_split["val"], "lesion leaked between train and val"
    assert not lesion_ids_in_split["train"] & lesion_ids_in_split["test"], "lesion leaked between train and test"
    assert not lesion_ids_in_split["val"] & lesion_ids_in_split["test"], "lesion leaked between val and test"
    return split_of_row


def main():
    """Reads the metadata, splits it, writes the CSV, and prints class counts per split."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--metadata", type=Path, default=REPO_DIR / "data/raw/HAM10000_metadata.csv")
    argument_parser.add_argument("--out", type=Path, default=REPO_DIR / "data/split.csv")
    command_line_arguments = argument_parser.parse_args()

    image_metadata = pd.read_csv(command_line_arguments.metadata)
    image_metadata["split"] = split_by_lesion(image_metadata)
    image_metadata[["image_id", "lesion_id", "dx", "split"]].to_csv(command_line_arguments.out, index=False)
    print(f"wrote {command_line_arguments.out}")
    print(pd.crosstab(image_metadata["dx"], image_metadata["split"], margins=True))


if __name__ == "__main__":
    main()
