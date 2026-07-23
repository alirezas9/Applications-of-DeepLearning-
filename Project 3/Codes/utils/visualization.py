"""
utils/visualization.py
──────────────────────
Shared plotting helpers for segmentation results.
Used by scripts/evaluate.py and notebooks/exploratory.ipynb.
"""

from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch


# ── Colour palette for the 9 unified classes ──────────────────────────────
# One visually distinct colour per class; same order as UNIFIED_CLASSES.
CLASS_PALETTE = np.array([
    [ 50,  50,  50],   # 0  Background    – dark grey
    [ 34, 139,  34],   # 1  Field         – forest green
    [  0, 100, 255],   # 2  Player        – blue
    [255, 140,   0],   # 3  Goalkeeper    – orange
    [220,  20,  60],   # 4  Referee       – crimson
    [255, 215,   0],   # 5  Ball          – gold
    [240, 240, 240],   # 6  Goal Bar      – near-white
    [138,  43, 226],   # 7  Advertisement – purple
    [255, 105, 180],   # 8  Audience      – hot-pink
], dtype=np.uint8)

IGNORE_COLOUR = np.array([200, 200, 200], dtype=np.uint8)   # grey


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation so an image tensor can be displayed.

    Args:
        tensor: (3, H, W) float32 normalised image tensor.

    Returns:
        (H, W, 3) float32 ndarray in [0, 1].
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img  = tensor.permute(1, 2, 0).cpu().numpy()
    return np.clip(img * std + mean, 0.0, 1.0)


def label_to_rgb(label: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    """
    Convert an (H, W) int64 label mask to an (H, W, 3) uint8 colour image.

    Args:
        label:        2-D array of class indices.
        ignore_index: pixels with this value are coloured grey.

    Returns:
        (H, W, 3) uint8 RGB image.
    """
    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    for c, colour in enumerate(CLASS_PALETTE):
        rgb[label == c] = colour
    rgb[label == ignore_index] = IGNORE_COLOUR
    return rgb


def make_legend_handles(class_names: List[str],
                        present: Optional[List[int]] = None):
    """
    Return matplotlib Patch handles for a legend.

    Args:
        class_names: list of class name strings.
        present:     if given, only include classes whose indices are in this list.
    """
    indices = present if present is not None else range(len(class_names))
    return [
        mpatches.Patch(
            facecolor=CLASS_PALETTE[i] / 255.0,
            edgecolor='black', linewidth=0.4,
            label=f'{i}  {class_names[i]}',
        )
        for i in indices if i < len(CLASS_PALETTE)
    ]


def plot_comparison_grid(
    images:     List[np.ndarray],   # list of (H,W,3) float [0,1]
    gt_masks:   List[np.ndarray],   # list of (H,W,3) uint8 colour masks
    pred_masks: List[np.ndarray],   # list of (H,W,3) uint8 colour masks
    class_names: List[str],
    title: str = '',
    save_path: Optional[str] = None,
) -> None:
    """
    Plot a grid of  N rows × 3 columns:
        col 0 – Original image
        col 1 – Ground-truth mask
        col 2 – Predicted mask

    Args:
        images      : denormalised RGB images.
        gt_masks    : colour-coded ground-truth label masks.
        pred_masks  : colour-coded predicted label masks.
        class_names : list of class name strings (for the legend).
        title       : overall figure title.
        save_path   : if given, save the figure to this path.
    """
    n = len(images)
    assert n == len(gt_masks) == len(pred_masks), \
        'images, gt_masks and pred_masks must have the same length.'

    col_titles = ['Original Image', 'Ground Truth', 'Prediction']
    fig, axes  = plt.subplots(n, 3, figsize=(13, 4.2 * n),
                              squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)

    for row in range(n):
        for col, (data, col_title) in enumerate(
            zip([images[row], gt_masks[row], pred_masks[row]], col_titles)
        ):
            ax = axes[row][col]
            ax.imshow(data)
            ax.axis('off')
            if row == 0:
                ax.set_title(col_title, fontsize=11, fontweight='bold')

        # Legend on the prediction column: show classes present in either GT or pred
        gt_cls   = set(np.unique(gt_masks[row].reshape(-1, 3), axis=0).tolist())
        # Identify present class indices from palette
        present  = [
            i for i, c in enumerate(CLASS_PALETTE)
            if tuple(c) in {tuple(r) for r in
                            np.unique(gt_masks[row].reshape(-1, 3), axis=0)}
               or tuple(c) in {tuple(r) for r in
                                np.unique(pred_masks[row].reshape(-1, 3), axis=0)}
        ]
        handles = make_legend_handles(class_names, present)
        axes[row][2].legend(
            handles=handles, loc='lower right',
            fontsize=7, framealpha=0.85,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'[Plot] Saved → {save_path}')

    plt.show()