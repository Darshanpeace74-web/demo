#!/usr/bin/env python3
"""
Training entrypoint for NIMA model.

Use this from the project root (so `selector` is importable), e.g.:
    python -m selector.src.train.train_nima
or simply:
    python selector/src/train/train_nima.py

This file fixes the import paths so they match the package layout used across the repo.
"""
import os
import torch

from selector.src.dataset.ava_dataset import AVADataset
from selector.src.deep.nima_model import NIMAModel
from selector.src.train.nima_trainer import NIMATrainer


def main():
    # — config / paths
    csv_file = "ava_labels.csv"
    image_root = "ava_images"
    checkpoints_dir = "checkpoints"
    epochs = 8
    batch_size = 16
    device = "cpu"  # or "cuda"

    # dataset
    dataset = AVADataset(csv_file=csv_file, image_root=image_root)

    # model
    model = NIMAModel(num_classes=10, pretrained=False)

    # trainer
    trainer = NIMATrainer(model, device=device)

    # train
    trainer.train(dataset, epochs=epochs, batch_size=batch_size)

    # save
    os.makedirs(checkpoints_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(checkpoints_dir, "nima_best.pt"))
    print("✅ Model saved")


if __name__ == "__main__":
    main()