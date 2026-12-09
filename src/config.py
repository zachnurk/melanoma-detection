"""Tunable training settings. Edit here, then run ./kaggle/setup.sh. Each run saves these into metrics.json.

Compare runs on validation macro-F1 only. The test set is scored once, by the final model.
"""

# "efficientnet_b0" or "resnet50" (the midterm model).
# Scripts that load a checkpoint build this architecture, so match it to the .pt file.
ARCHITECTURE = "efficientnet_b0"

# Stage 1 trains only the new 7-class head on frozen ImageNet features.
HEAD_EPOCHS = 5
HEAD_LEARNING_RATE = 1e-3

# Stage 2 unfreezes the whole network at a much lower learning rate.
FINETUNE_EPOCHS = 10
FINETUNE_LEARNING_RATE = 1e-5

BATCH_SIZE = 32
IMAGE_SIZE = 224  # ImageNet input size for both ResNet-50 and EfficientNet-B0
ROTATION_DEGREES = 20  # max random rotation for training images
# Test-time rule: predict mel when P(mel) >= this, else the top other class.
# Chosen on val with src/scripts/sweep_melanoma_threshold.py. Epoch picking uses argmax.
MELANOMA_THRESHOLD = 0.20
RANDOM_SEED = 422  # model init and batch order; the data split has its own seed in scripts/make_split.py
