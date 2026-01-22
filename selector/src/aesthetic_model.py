# Aesthetic scoring model (MobileNetV2 backbone)
# Minimal dependency: torch, torchvision, PIL, numpy
from typing import Union, List, Dict, Optional
from pathlib import Path
import os

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v2

try:
    # Newer torchvision exposes weights enums
    from torchvision.models import MobileNet_V2_Weights  # type: ignore
    _HAS_WEIGHTS_ENUM = True
except Exception:
    _HAS_WEIGHTS_ENUM = False


class AestheticModel:
    """
    NIMA-style single-output aesthetic scoring model using MobileNetV2.

    Output:
        - float score in [0.0, 1.0]

    Notes:
        - Classification head is randomly initialized by default (set pretrained=True to load ImageNet backbone weights).
        - For production, fine-tune on an aesthetic dataset.
    """

    def __init__(self, device: Optional[str] = None, pretrained: bool = True):
        """
        Args:
            device: 'cuda' or 'cpu' or None (auto-detect)
            pretrained: If True, loads ImageNet weights for the backbone (if available).
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Build backbone safely across torchvision versions
        if pretrained and _HAS_WEIGHTS_ENUM:
            weights = MobileNet_V2_Weights.DEFAULT
        else:
            # torchvision older API or user requested no pretrained weights
            weights = "DEFAULT" if pretrained else None

        try:
            backbone = mobilenet_v2(weights=weights)
        except Exception:
            # Fallback: try without weights arg (older versions)
            backbone = mobilenet_v2(pretrained=(weights is not None and weights != "DEFAULT"))

        # Replace classifier with a single-regression head that outputs in [0,1]
        # MobileNetV2 sets `last_channel` (e.g. 1280) which we can reuse
        in_features = getattr(backbone, "last_channel", None)
        if in_features is None:
            # Fallback: attempt to infer from existing classifier
            try:
                in_features = backbone.classifier[-1].in_features  # type: ignore
            except Exception:
                raise RuntimeError("Unable to determine backbone feature dimension")

        backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        self.model = backbone.to(self.device)
        self.model.eval()

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

        # Metadata for checkpoints
        self._meta = {
            "backbone": "MobileNetV2",
            "pretrained_backbone": bool(pretrained and _HAS_WEIGHTS_ENUM)
        }

    # -------------------------
    # Persistence
    # -------------------------
    def save(self, path: str):
        """
        Save model state_dict and metadata.
        """
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "meta": self._meta,
            "device": self.device
        }, str(path_obj))
        print(f"Model saved to: {path}")

    @classmethod
    def load_from_checkpoint(cls, path: str, device: Optional[str] = None) -> "AestheticModel":
        """
        Create a new AestheticModel instance and load weights from checkpoint.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        # Create temporary instance (pretrained flag doesn't matter, we'll overwrite weights)
        instance = cls(device=device, pretrained=False)

        checkpoint = torch.load(path, map_location=instance.device)
        instance.model.load_state_dict(checkpoint["model_state_dict"])
        instance.model.to(instance.device)
        instance.model.eval()

        # load meta if present
        if "meta" in checkpoint:
            instance._meta.update(checkpoint["meta"])

        print(f"Model loaded from: {path}")
        return instance

    # -------------------------
    # Scoring
    # -------------------------
    def score_image(self, image: Union[str, np.ndarray, Image.Image]) -> float:
        """
        Score a single image. Returns float in [0,1].

        Raises:
            FileNotFoundError, ValueError, TypeError on invalid input.
        """
        pil = self._load_and_validate_image(image)
        tensor = self.transform(pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(tensor)

        # Expect shape (1,1) or (1,)
        try:
            score = float(out.view(-1)[0].item())
        except Exception as e:
            raise RuntimeError("Unexpected model output shape while scoring single image") from e

        return max(0.0, min(1.0, score))

    def score_batch(self, images: List[Union[str, np.ndarray, Image.Image]]) -> List[float]:
        """
        Score a batch of images. Returns list of floats (same length as inputs).
        Invalid images are replaced with a black image and a warning is printed.
        """
        tensors = []
        n = len(images)
        for idx, img in enumerate(images):
            try:
                pil = self._load_and_validate_image(img)
                tensors.append(self.transform(pil))
            except Exception as e:
                print(f"Warning: image[{idx}] skipped due to error: {e}; substituting black image")
                tensors.append(self.transform(Image.new("RGB", (224, 224), "black")))

        if not tensors:
            return []

        batch = torch.stack(tensors).to(self.device)

        with torch.no_grad():
            out = self.model(batch)

        # Normalize output shape to (N,)
        out = out.view(batch.shape[0], -1)
        if out.shape[1] != 1:
            # If model returns unexpected shape, attempt to reduce
            out = out.mean(dim=1, keepdim=True)

        scores = out.squeeze(1).cpu().numpy()

        # Ensure we return a Python list of floats of length n
        if np.isscalar(scores):
            return [float(scores)]
        return [float(x) for x in scores.tolist()]

    # -------------------------
    # Training helpers
    # -------------------------
    def train_mode(self):
        self.model.train()
        print("Model set to train mode")

    def eval_mode(self):
        self.model.eval()
        print("Model set to eval mode")

    def get_trainable_parameters(self, backbone_lr: float = 1e-4, head_lr: float = 1e-3):
        """
        Returns parameter groups for optimizer:
            - classifier/head uses head_lr
            - feature extractor uses backbone_lr
        """
        return [
            {"params": self.model.classifier.parameters(), "lr": head_lr},
            {"params": self.model.features.parameters(), "lr": backbone_lr}
        ]

    # -------------------------
    # Utilities
    # -------------------------
    def _load_and_validate_image(self, image: Union[str, np.ndarray, Image.Image]) -> Image.Image:
        """
        Accepts path / numpy array / PIL.Image and returns RGB PIL.Image
        """
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            pil_image = Image.open(image).convert("RGB")

        elif isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] not in (3, 4):
                raise ValueError(f"Invalid array shape: {image.shape}. Expected HxWx3 or HxWx4")
            # Assume RGB ordering; if you have BGR, convert before calling
            pil_image = Image.fromarray(image).convert("RGB")

        elif isinstance(image, Image.Image):
            pil_image = image.convert("RGB")

        else:
            raise TypeError(f"Unsupported image type: {type(image)}. Expected str, numpy.ndarray, or PIL.Image")

        if pil_image.width == 0 or pil_image.height == 0:
            raise ValueError("Image has zero dimensions")

        return pil_image

    def get_model_info(self) -> Dict:
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "backbone": self._meta.get("backbone", "MobileNetV2"),
            "input_size": (224, 224),
            "output_range": "[0, 1]",
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": self.device,
            "model_state": "train" if self.model.training else "eval",
            "meta": dict(self._meta)
        }


if __name__ == "__main__":
    # Quick smoke test (does not require any local images)
    model = AestheticModel(pretrained=False)
    arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    print("Random image score:", model.score_image(arr))