"""
Utility package for selector.

Exposes:
- resize_image
- validate_image
- iou (for face/person tracking)
"""

# Image utilities
from .image_utils import resize_image, validate_image

# Tracking utilities
from .tracking import iou

__all__ = [
    "resize_image",
    "validate_image",
    "iou",
]
