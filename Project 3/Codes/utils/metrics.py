from typing import List, Tuple

import torch


def update_confusion_matrix(
    conf_matrix: torch.Tensor,
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> torch.Tensor:
    """
    Accumulate one batch into a running (num_classes × num_classes)
    confusion matrix stored on CPU.

    Args:
        conf_matrix  : running matrix, shape (num_classes, num_classes), int64.
        preds        : predicted class indices, shape (B, H, W), int64, CPU.
        labels       : ground-truth class indices, shape (B, H, W), int64, CPU.
        num_classes  : total number of classes.
        ignore_index : pixels with this label are excluded.

    Returns:
        Updated conf_matrix (in-place, also returned for chaining).
    """
    valid    = labels != ignore_index           # boolean mask (B, H, W)
    pred_1d  = preds[valid].long()             # flat predicted indices
    lbl_1d   = labels[valid].long()            # flat GT indices

    # Encode each (GT, pred) pair as a single integer, then histogram
    counts = torch.bincount(
        num_classes * lbl_1d + pred_1d,
        minlength=num_classes ** 2,
    )
    conf_matrix += counts.reshape(num_classes, num_classes)
    return conf_matrix


def compute_miou(
    conf_matrix: torch.Tensor,
    num_classes: int,
    ignore_absent: bool = True,
) -> Tuple[float, List[float]]:
    """
    Derive mean IoU from an accumulated confusion matrix.

    IoU for class c:
        TP_c / (TP_c + FP_c + FN_c)
      = conf[c,c] / (col_sum_c + row_sum_c - conf[c,c])

    Args:
        conf_matrix   : shape (num_classes, num_classes), int64.
        num_classes   : total number of classes.
        ignore_absent : if True, classes that never appear in the GT
                        are excluded from the mean (standard practice).

    Returns:
        miou          : scalar mean IoU (float).
        per_class_iou : list of per-class IoU values (float), length num_classes.
                        Absent classes are 0.0 when ignore_absent=True.
    """
    tp  = conf_matrix.diag().float()                    # (C,)
    fp  = conf_matrix.sum(dim=0).float() - tp           # pred=c but GT≠c
    fn  = conf_matrix.sum(dim=1).float() - tp           # GT=c but pred≠c
    iou = tp / (tp + fp + fn + 1e-8)                    # (C,) per-class IoU

    per_class_iou = iou.tolist()

    if ignore_absent:
        present = conf_matrix.sum(dim=1) > 0            # classes with GT pixels
        miou    = iou[present].mean().item() if present.any() else 0.0
    else:
        miou = iou.mean().item()

    return miou, per_class_iou
