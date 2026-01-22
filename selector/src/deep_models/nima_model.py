#!/usr/bin/env python3
"""
NIMA-style aesthetic predictor (MobileNetV3-large backbone)

Notes:
- By default this returns logits (no Softmax). Apply softmax outside when you
  need a probability distribution.
- You can enable pretrained ImageNet weights via pretrained=True.
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    # Newer torchvision weight enum
    from torchvision.models import MobileNet_V3_Large_Weights  # type: ignore
    _HAS_WEIGHTS_ENUM = True
except Exception:
    _HAS_WEIGHTS_ENUM = False


class NIMAModel(nn.Module):
    """
    NIMA-style aesthetic predictor
    Output: logits for `num_classes` bins (e.g. 10 bins)
    """

    def __init__(self,
                 num_classes: int = 10,
                 pretrained: bool = True,
                 dropout_rate: float = 0.5):
        super().__init__()

        # Load MobileNetV3-Large backbone with/without pretrained weights
        weights = None
        if pretrained:
            if _HAS_WEIGHTS_ENUM:
                weights = MobileNet_V3_Large_Weights.DEFAULT
            else:
                # older torchvision API will use pretrained=True below
                weights = "DEFAULT"

        try:
            if _HAS_WEIGHTS_ENUM:
                base = models.mobilenet_v3_large(weights=weights)
            else:
                base = models.mobilenet_v3_large(pretrained=(weights is not None and weights != "DEFAULT"))
        except Exception:
            # Fallback: no pretrained
            base = models.mobilenet_v3_large(pretrained=False)

        # Keep feature extractor and pooling
        self.features = base.features  # convolutional feature extractor
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Try to infer feature vector dimension
        feat_dim = None
        try:
            # Many torchvision models put a Linear at classifier[0] with in_features
            if hasattr(base, "classifier") and isinstance(base.classifier, nn.Sequential):
                first = base.classifier[0]
                if hasattr(first, "in_features"):
                    feat_dim = first.in_features
        except Exception:
            feat_dim = None

        # Fallbacks
        if feat_dim is None:
            feat_dim = getattr(base, "last_channel", None)

        # Final fallback value (MobileNetV3-Large typical last conv channels)
        if feat_dim is None:
            feat_dim = 960

        # Classification head (logits)
        self.fc = nn.Sequential(
            nn.Linear(int(feat_dim), 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, int(num_classes))
        )

        # Keep track of config
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input tensor (N, C, H, W)
        Returns:
            logits tensor (N, num_classes)
        """
        x = self.features(x)
        x = self.pool(x)
        x = x.reshape(x.size(0), -1)
        logits = self.fc(x)
        return logits