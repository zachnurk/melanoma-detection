"""Builds the CNN, freezes and unfreezes it, and makes the class-weighted loss."""
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torchvision import models

import config
from training.data import CLASS_NAMES


def pick_compute_device():
    """Uses an NVIDIA GPU if present, then an Apple GPU, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Proposal, Algorithms: ResNet-50 pretrained on ImageNet, with its classification layer
# replaced by a new one for our 7 classes.
def build_model(architecture=config.ARCHITECTURE):
    """ImageNet CNN with its 1000-class head swapped for a 7-class one."""
    if architecture == "efficientnet_b0":
        efficientnet_weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=efficientnet_weights)
        # classifier is (Dropout, Linear); keep the dropout, replace the Linear
        head_input_size = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(head_input_size, len(CLASS_NAMES))
        return model
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def load_trained_model(checkpoint_path, compute_device):
    """Builds the architecture a checkpoint was trained with, then loads its weights."""
    state_dict = torch.load(checkpoint_path, map_location=compute_device)
    architecture = "resnet50" if "fc.weight" in state_dict else "efficientnet_b0"
    model = build_model(architecture).to(compute_device)
    model.load_state_dict(state_dict)
    return model


# Proposal, Possible Challenges 1 (class imbalance): the proposal says to sample minority classes
# more often. We weight the loss instead. Same goal, without showing the same images repeatedly.
def make_weighted_loss(train_class_indices, compute_device):
    """Rare classes weigh more, so predicting "nv" for everything cannot minimize the loss."""
    # "balanced" weight per class = number of images / (7 * images in that class)
    class_weights = compute_class_weight("balanced", classes=np.arange(len(CLASS_NAMES)), y=train_class_indices)
    return nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=compute_device))


# Proposal, Algorithms: train the new layer with the rest of the network frozen,
# then unfreeze everything and continue at a lower learning rate.
def freeze_backbone(model):
    """Stage 1 setup: lock every pretrained layer. Only the classification head can learn."""
    model.requires_grad_(False)
    classification_head = model.fc if hasattr(model, "fc") else model.classifier
    classification_head.requires_grad_(True)


def unfreeze_all(model):
    """Stage 2 setup: every layer can learn again."""
    model.requires_grad_(True)
