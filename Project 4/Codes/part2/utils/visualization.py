"""
Plotting utilities:
  * plot_training_curves - loss / accuracy curves for section 1
  * plot_attention_maps  - CLS attention-map figures for section 2-b
"""

import os

import torch
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Section 1: loss / accuracy curves
# ----------------------------------------------------------------------
def plot_training_curves(history, save_path, title_prefix=""):
    """
    history: dict with keys "train_loss", "val_loss", "train_acc", "val_acc"
             -> list[float] (one entry per epoch)

    Saves a single figure with two subplots (loss, accuracy) to `save_path`.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title(f"{title_prefix} Loss".strip())
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="validation")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title(f"{title_prefix} Accuracy".strip())
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[saved] {save_path}")


# ----------------------------------------------------------------------
# Section 2-b: CLS attention maps
# ----------------------------------------------------------------------
def _denormalize(img_tensor, mean, std):
    mean_t = torch.tensor(mean).view(-1, 1, 1)
    std_t = torch.tensor(std).view(-1, 1, 1)
    img = img_tensor.detach().cpu() * std_t + mean_t
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def plot_attention_maps(
    model,
    images,
    mean,
    std,
    layers,
    head_index,
    save_dir,
    device,
    file_prefix="attn",
):
    """
    For each image in `images`, plots a row per requested layer:
        [ patched input image | first-head CLS attention | mean-head CLS attention ]
    matching the example figure in the assignment.

    images : Tensor (num_images, C, H, W), already normalized as fed to the model.
    layers : list[int]  1-indexed encoder-layer numbers (e.g. [1, 2, 4]).
    """
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    images = images.to(device)

    _, attentions = model(images, return_attention=True)
    # attentions: list (num_layers) of (B, heads, N, N)

    grid_size = model.grid_size
    patch_size = images.shape[-1] // grid_size
    num_images = images.shape[0]

    for img_idx in range(num_images):
        fig, axes = plt.subplots(len(layers), 3, figsize=(9, 3 * len(layers)))
        if len(layers) == 1:
            axes = axes[None, :]

        orig_img = _denormalize(images[img_idx], mean, std)

        for row, layer_num in enumerate(layers):
            attn = attentions[layer_num - 1][img_idx]            # (heads, N, N)
            # row 0 = CLS query; drop column 0 (CLS key) to keep only patches
            cls_row_all_heads = attn[:, 0, 1:]                   # (heads, num_patches)

            first_head_map = (
                cls_row_all_heads[head_index].reshape(grid_size, grid_size).cpu().numpy()
            )
            mean_head_map = (
                cls_row_all_heads.mean(dim=0).reshape(grid_size, grid_size).cpu().numpy()
            )

            ax_img = axes[row, 0]
            ax_img.imshow(orig_img)
            for g in range(1, grid_size):
                ax_img.axvline(x=g * patch_size - 0.5, color="gray", linewidth=0.5, alpha=0.6)
                ax_img.axhline(y=g * patch_size - 0.5, color="gray", linewidth=0.5, alpha=0.6)
            ax_img.set_title(f"Patched Input (L{layer_num})")
            ax_img.axis("off")

            axes[row, 1].imshow(first_head_map, cmap="Greens")
            axes[row, 1].set_title("First Attention Head")
            axes[row, 1].axis("off")

            axes[row, 2].imshow(mean_head_map, cmap="Greens")
            axes[row, 2].set_title("Mean Attention of Heads")
            axes[row, 2].axis("off")

        fig.tight_layout()
        save_path = os.path.join(save_dir, f"{file_prefix}_image{img_idx + 1}.png")
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"[saved] {save_path}")
