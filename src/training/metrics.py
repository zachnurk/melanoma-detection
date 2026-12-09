"""Predictions and metrics. Shared by training (validation) and the final test score."""
import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import config
from training.data import CLASS_NAMES

ALL_CLASS_INDICES = list(range(len(CLASS_NAMES)))
MELANOMA_CLASS_INDEX = CLASS_NAMES.index("mel")


@torch.no_grad()
def predict_class_probabilities(model, eval_loader, compute_device):
    """Runs the model without training. Returns (true labels, softmax probabilities)."""
    model.eval()
    true_labels, class_probabilities = [], []
    for image_batch, label_batch in eval_loader:
        batch_logits = model(image_batch.to(compute_device))
        class_probabilities.append(batch_logits.softmax(dim=1).cpu().numpy())
        true_labels.extend(label_batch.tolist())
    return np.array(true_labels), np.concatenate(class_probabilities)


def predict_with_melanoma_threshold(class_probabilities, melanoma_threshold):
    """mel when P(mel) >= threshold, else the most likely of the other six classes."""
    non_melanoma_probabilities = class_probabilities.copy()
    non_melanoma_probabilities[:, MELANOMA_CLASS_INDEX] = -1
    predicted_labels = non_melanoma_probabilities.argmax(axis=1)
    melanoma_probabilities = class_probabilities[:, MELANOMA_CLASS_INDEX]
    predicted_labels[melanoma_probabilities >= melanoma_threshold] = MELANOMA_CLASS_INDEX
    return predicted_labels


def predict(model, eval_loader, compute_device):
    """Plain argmax predictions, used to pick the best epoch. Returns (true, pred)."""
    true_labels, class_probabilities = predict_class_probabilities(
        model, eval_loader, compute_device
    )
    return true_labels, class_probabilities.argmax(axis=1)


def macro_f1(true_labels, predicted_labels):
    """F1 averaged over all 7 classes, each weighted equally. Our main measure."""
    return f1_score(true_labels, predicted_labels, average="macro", labels=ALL_CLASS_INDICES, zero_division=0)


# Proposal, Abstract and Data Analysis: accuracy, precision, recall, per-class F1, and a confusion
# matrix, with macro-F1 as the main measure. Not done yet: validation loss and learning rate plots,
# and the Wald or Wilson interval on accuracy (Expected Outcomes).
def score_test_set(model, test_loader, compute_device, melanoma_threshold=config.MELANOMA_THRESHOLD):
    """Scores the test set with the melanoma threshold (None = plain argmax). Call once, after training."""
    test_true_labels, test_class_probabilities = predict_class_probabilities(
        model, test_loader, compute_device
    )
    if melanoma_threshold is None:
        test_predicted_labels = test_class_probabilities.argmax(axis=1)
    else:
        test_predicted_labels = predict_with_melanoma_threshold(
            test_class_probabilities, melanoma_threshold
        )
    per_class_report = classification_report(
        test_true_labels, test_predicted_labels,
        labels=ALL_CLASS_INDICES, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    return {
        "macro_f1": macro_f1(test_true_labels, test_predicted_labels),
        "balanced_accuracy": balanced_accuracy_score(test_true_labels, test_predicted_labels),
        "melanoma_recall": per_class_report["mel"]["recall"],
        "melanoma_threshold": melanoma_threshold,
        "per_class": per_class_report,
        "confusion_matrix": confusion_matrix(
            test_true_labels, test_predicted_labels, labels=ALL_CLASS_INDICES
        ).tolist(),
        "class_names": CLASS_NAMES,
    }
