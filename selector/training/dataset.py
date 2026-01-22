#!/usr/bin/env python3
"""
AVADataset - robust AVA-style dataset loader for training NIMA-like models.

Improvements over the minimal implementation:
- Robust CSV parsing (skips empty/bad lines)
- Optional transform pipeline (for torchvision transforms)
- Uses torch.from_numpy where appropriate
- Defensive handling when ratings sum to zero (falls back to uniform distribution)
- Helpful errors when an image file is missing or unreadable
- Type hints and a small smoke-test when run directly
"""
from pathlib import Path
from typing import Optional, Callable, List, Tuple
import csv

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class AVADataset(Dataset):
    """
    AVA-style dataset loader.

    CSV format (per line):
      image_filename, r1, r2, ..., rK

    - image_root is joined with image_filename
    - ratings are normalized to sum==1.0
    - transform (optional) should accept a HxWxC numpy array (RGB float32 0..1)
      or a torch.Tensor depending on your pipeline.
    """

    def __init__(
        self,
        csv_file: str,
        image_root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        num_classes: Optional[int] = None,
        skip_bad: bool = False,
    ):
        self.image_root = Path(image_root)
        self.transform = transform
        self.target_transform = target_transform
        self.samples: List[Tuple[str, np.ndarray]] = []

        csv_path = Path(csv_file)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        with csv_path.open("r", newline="") as fh:
            reader = csv.reader(fh)
            for parts in reader:
                if not parts:
                    continue
                # skip comment/header lines that don't look like data
                if len(parts) < 2:
                    continue
                img_name = parts[0].strip()
                if img_name == "" or img_name.lower().startswith("filename"):
                    # likely a header row
                    continue
                try:
                    ratings = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                except ValueError:
                    # malformed ratings - skip
                    if skip_bad:
                        continue
                    raise ValueError(f"Malformed ratings in CSV line: {parts}")

                if ratings.size == 0:
                    if skip_bad:
                        continue
                    raise ValueError(f"No rating values for image: {img_name}")

                s = ratings.sum()
                if s <= 0.0 or np.isnan(s):
                    # fallback: uniform distribution
                    if num_classes is None:
                        ncls = ratings.size
                    else:
                        ncls = num_classes
                    ratings = np.ones((ncls,), dtype=np.float32) / float(ncls)
                else:
                    ratings = ratings / float(s)

                # if num_classes specified but ratings length differs, try to adapt
                if num_classes is not None and ratings.size != num_classes:
                    # If ratings are fewer, pad with small values; if larger, truncate
                    if ratings.size < num_classes:
                        pad = np.zeros((num_classes - ratings.size,), dtype=np.float32)
                        ratings = np.concatenate([ratings, pad])
                    else:
                        ratings = ratings[:num_classes]
                    # renormalize
                    s2 = ratings.sum()
                    if s2 <= 0.0:
                        ratings = np.ones((num_classes,), dtype=np.float32) / float(num_classes)
                    else:
                        ratings = ratings / s2

                self.samples.append((img_name, ratings))

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples found in CSV: {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_name, ratings = self.samples[idx]
        img_path = self.image_root / img_name

        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"cv2 failed to read image: {img_path}")

        # Resize only if required by transform; default: keep original size then resize below
        # Convert BGR -> RGB and scale to 0..1 float32
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # If a transform is provided (e.g., torchvision transforms), it may expect PIL.Image or tensor.
        # We pass the numpy array; user-provided transform should accept it, or they can wrap it.
        if self.transform is not None:
            img_out = self.transform(img_rgb)
        else:
            # Default behaviour: resize to 224x224 and convert to torch.Tensor CHW
            img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            # convert to tensor (C,H,W)
            img_out = torch.from_numpy(img_resized).permute(2, 0, 1).contiguous().float()

        target = torch.from_numpy(ratings.copy()).float()
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img_out, target


if __name__ == "__main__":
    # Quick smoke test
    import tempfile
    from pathlib import Path

    # create a tiny CSV and a random image to test loader
    tmp = Path(tempfile.mkdtemp())
    img_root = tmp / "images"
    img_root.mkdir()
    img_path = img_root / "test.jpg"

    # write a small random image
    dummy = (np.random.rand(128, 160, 3) * 255).astype(np.uint8)
    cv2.imwrite(str(img_path), dummy)

    csv_file = tmp / "dataset.csv"
    with csv_file.open("w", newline="") as fh:
        fh.write("test.jpg,1,2,3,4,5,6,7,8,9,10\n")

    ds = AVADataset(str(csv_file), str(img_root))
    img_tensor, ratings = ds[0]
    print("Loaded image tensor shape:", getattr(img_tensor, "shape", None))
    print("Loaded ratings:", ratings.numpy())