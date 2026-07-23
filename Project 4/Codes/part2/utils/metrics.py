"""
Small helper utilities for tracking and computing classification metrics.
"""

import torch


class AverageMeter:
    """Keeps a running average of a scalar value (e.g. loss, accuracy) over batches."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += value * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count > 0 else 0.0


@torch.no_grad()
def accuracy(logits, targets):
    """Top-1 accuracy for a batch. Returns a float in [0, 1]."""
    preds = logits.argmax(dim=-1)
    correct = (preds == targets).float().sum()
    return (correct / targets.size(0)).item()
