"""Zone-wise CNN models for Devanagari character recognition.

Devanagari words are split into upper, middle, and lower zones (see
``src/segmentation.py``), and each zone gets its own classifier.
``CompoundCharacterCNN`` handles compound characters after median
bisection. These models are a training framework: they are untrained
until weights are produced with ``scripts/train_ocr.py`` on a real
labelled dataset, so predictions before training are meaningless.

Class counts: the middle zone default (148) matches
``scripts/generate_synthetic_data.py``. The upper/lower/compound
defaults are placeholders -- set ``num_classes`` from your dataset's
label mapping before training those zones.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 64


class ZoneCNN(nn.Module):
    """Small CNN for single-channel 64x64 character-zone images."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (1, H, W) as well as batched (N, 1, H, W).
        if x.dim() == 3:
            x = x.unsqueeze(0)
        return self.classifier(self.features(x))


class UpperZoneCNN(ZoneCNN):
    """Classifier for upper-zone modifiers (above the Shirorekha)."""

    def __init__(self, num_classes: int = 32):
        super().__init__(num_classes=num_classes)


class MiddleZoneCNN(ZoneCNN):
    """Classifier for middle-zone base characters (148 classes)."""

    def __init__(self, num_classes: int = 148):
        super().__init__(num_classes=num_classes)


class LowerZoneCNN(ZoneCNN):
    """Classifier for lower-zone modifiers (matras, halant)."""

    def __init__(self, num_classes: int = 32):
        super().__init__(num_classes=num_classes)


class CompoundCharacterCNN(ZoneCNN):
    """Classifier for bisected compound-character halves."""

    def __init__(self, num_classes: int = 148):
        super().__init__(num_classes=num_classes)


def preprocess_for_cnn(image: np.ndarray) -> torch.Tensor:
    """Turn a zone image into a (1, 1, 64, 64) float tensor in [0, 1].

    Handles colour images, empty zones (a word may have no upper or
    lower modifiers), and white-background scans: if the image is
    mostly bright it is inverted so the foreground is bright on a dark
    background, matching the training images from
    ``scripts/generate_synthetic_data.py``. Keep this in sync with the
    preprocessing used when training on a real dataset.
    """
    if image is None or image.size == 0:
        return torch.zeros(1, 1, INPUT_SIZE, INPUT_SIZE)

    img = np.asarray(image)
    if img.ndim == 3:
        img = img.mean(axis=2)

    img = img.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    if img.mean() > 0.5:
        img = 1.0 - img

    tensor = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0).unsqueeze(0)
    if tensor.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
        tensor = F.interpolate(
            tensor, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False
        )
    return tensor.clamp(0.0, 1.0)
