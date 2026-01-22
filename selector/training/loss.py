#!/usr/bin/env python3
"""
Earth Mover's Distance (EMD) loss for rating/distribution prediction.

This implementation is robust and configurable:
- Optionally applies softmax to model outputs (logits -> probs)
- Optionally normalizes target vectors to sum to 1 (useful if targets are counts)
- Supports squared EMD (default) or root-EMD via `sqrt` flag
- Configurable reduction: "mean", "sum", or "none"
- Numerical stability guards (eps)

References:
- Original NIMA/Earth Mover's Distance usage for aesthetic distributions.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class EMDLoss(nn.Module):
    def __init__(
        self,
        apply_softmax: bool = True,
        normalize_target: bool = True,
        sqrt: bool = False,
        reduction: str = "mean",
        eps: float = 1e-12,
    ):
        """
        Args:
            apply_softmax: If True, apply softmax to `pred` (assumes logits).
            normalize_target: If True, renormalize `target` so each row sums to 1.
            sqrt: If True, return sqrt of squared-EMD per sample (i.e. EMD); otherwise return squared-EMD.
            reduction: "mean" | "sum" | "none" - how to reduce per-sample losses.
            eps: small value to avoid division by zero / log-of-zero issues.
        """
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.apply_softmax = apply_softmax
        self.normalize_target = normalize_target
        self.sqrt = sqrt
        self.reduction = reduction
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred: shape (N, C) logits or probabilities
        target: shape (N, C) probabilities or counts

        Returns:
            loss: scalar (if reduction != 'none') or tensor of shape (N,) when reduction == 'none'
        """
        if pred.dim() != 2 or target.dim() != 2:
            raise ValueError("pred and target must be 2D tensors with shape (N, C)")

        # Convert to probabilities if requested
        if self.apply_softmax:
            probs_pred = F.softmax(pred, dim=1)
        else:
            probs_pred = pred

        # Ensure non-negative
        probs_pred = probs_pred.clamp(min=0.0)

        # Normalize target if requested (and handle zero-sum rows)
        tgt = target
        if self.normalize_target:
            # convert negative to zero, then renormalize per row
            tgt = tgt.clamp(min=0.0)
            row_sums = tgt.sum(dim=1, keepdim=True)
            # Avoid division by zero
            row_sums = row_sums + (row_sums == 0).float() * self.eps
            tgt = tgt / row_sums
        else:
            tgt = tgt.clamp(min=0.0)

        # CDFs along class dimension
        cdf_pred = torch.cumsum(probs_pred, dim=1)
        cdf_tgt = torch.cumsum(tgt, dim=1)

        # L2 distance between CDFs (squared EMD)
        diff = cdf_pred - cdf_tgt
        per_sample_squared_emd = torch.mean(diff * diff, dim=1)  # mean over bins -> per-sample

        if self.sqrt:
            per_sample_emd = torch.sqrt(per_sample_squared_emd + self.eps)
            losses = per_sample_emd
        else:
            losses = per_sample_squared_emd

        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses  # "none"