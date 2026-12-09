"""Loads HAM10000 images with their fixed split, and builds the train/val/test loaders."""
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Proposal, Preprocessing: the lesion_id split is made once by scripts/make_split.py and read here.
def load_image_metadata(data_dir, split_csv_path):
    """One row per image: lesion_id, image_id, dx, split, plus the image's path and class index.

    The split comes from split_csv_path (made once by scripts/make_split.py), so every run
    on every machine uses the same train, val and test images.
    """
    image_metadata = pd.read_csv(split_csv_path)

    # The Kaggle copy has each image folder twice (upper and lower case).
    # The dict keeps one path per image id.
    image_path_by_id = {image_path.stem: image_path for image_path in data_dir.rglob("*.jpg")}
    image_metadata["image_path"] = image_metadata["image_id"].map(image_path_by_id)
    assert image_metadata["image_path"].notna().all(), f"some images in {split_csv_path} are missing from {data_dir}"
    image_metadata["class_index"] = image_metadata["dx"].map(CLASS_NAMES.index)
    return image_metadata


class LesionImages(Dataset):
    """PyTorch dataset of lesion images: returns (transformed image tensor, class index)."""
    def __init__(self, image_paths, class_indices, image_transform):
        """Stores the image paths, their class indices, and the transform to apply."""
        self.image_paths = list(image_paths)
        self.class_indices = list(class_indices)
        self.image_transform = image_transform

    def __len__(self):
        """Number of images in this split."""
        return len(self.image_paths)

    def __getitem__(self, row_index):
        """Opens one image as RGB, transforms it, and returns it with its class index."""
        lesion_image = Image.open(self.image_paths[row_index]).convert("RGB")
        return self.image_transform(lesion_image), self.class_indices[row_index]


# Proposal, Preprocessing: resize to 224x224, normalize to the ImageNet mean and std,
# and randomly flip and rotate training images.
def make_loaders(image_metadata, batch_size, loader_worker_count):
    """Train images get random flips and rotations. Val and test images do not."""
    resize_and_normalize_steps = [
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(config.ROTATION_DEGREES),
        *resize_and_normalize_steps,
    ])
    eval_transform = transforms.Compose(resize_and_normalize_steps)

    loader_by_split = {}
    for split_name, image_transform in (
        ("train", train_transform),
        ("val", eval_transform),
        ("test", eval_transform),
    ):
        split_image_rows = image_metadata[image_metadata["split"] == split_name]
        split_dataset = LesionImages(split_image_rows["image_path"], split_image_rows["class_index"], image_transform)
        loader_by_split[split_name] = DataLoader(
            split_dataset,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=loader_worker_count,
        )
    return loader_by_split
