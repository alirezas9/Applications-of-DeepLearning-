import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple
import matplotlib.pyplot as plt  # ⬅️ Added for plotting curves

from models.losses import ManualFocalLoss
# Ignore index used in data_loader.py
IGNORE_INDEX = 255

def calculate_confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> np.ndarray:
    """Computes the confusion matrix for a single batch."""
    preds = preds.argmax(dim=1).flatten()
    labels = labels.flatten()

    valid_mask = (labels != IGNORE_INDEX)
    preds = preds[valid_mask]
    labels = labels[valid_mask]

    bincount_2d = torch.bincount(
        num_classes * labels + preds,
        minlength=num_classes ** 2
    )
    conf_matrix = bincount_2d.reshape(num_classes, num_classes).cpu().numpy()
    return conf_matrix

def compute_miou_from_confusion(conf_matrix: np.ndarray) -> Tuple[float, Dict[int, float]]:
    """Computes mIOU and per-class IOU from a global confusion matrix."""
    true_positive = np.diag(conf_matrix)
    false_positive = np.sum(conf_matrix, axis=0) - true_positive
    false_negative = np.sum(conf_matrix, axis=1) - true_positive

    denominator = true_positive + false_positive + false_negative + 1e-10
    ious = true_positive / denominator
    
    valid_classes = np.sum(conf_matrix, axis=1) > 0
    miou = np.nanmean(ious[valid_classes])

    class_ious = {i: ious[i] for i in range(len(ious))}
    return miou, class_ious

def save_metrics_plots(history: dict, save_dir: str):
    """
     Generates and saves a publication-quality side-by-side plot of 
    Loss curves and mIOU curves over epochs.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # 1. Plot Losses
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss", color="royalblue", lw=2)
    plt.plot(epochs, history["val_loss"], label="Val Loss", color="orange", lw=2, linestyle="--")
    plt.title("Training & Validation Loss", fontsize=12, fontweight='bold')
    plt.xlabel("Epochs", fontsize=10)
    plt.ylabel("Cross Entropy Loss", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    
    # 2. Plot mIOU
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["val_miou"], label="Val mIOU", color="forestgreen", lw=2)
    plt.title("Validation mean IoU (mIoU)", fontsize=12, fontweight='bold')
    plt.xlabel("Epochs", fontsize=10)
    plt.ylabel("mIoU", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "metrics_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()  # Close the figure to free memory
    print(f" Metrics curves successfully saved to: {plot_path}")

def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    cfg: dict
):
    """Main training orchestrator."""
    tcfg = cfg["training"]
    num_epochs = tcfg["num_epochs"]
    device = torch.device(tcfg["device"] if torch.cuda.is_available() else "cpu")
    save_dir = cfg["logging"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    model = model.to(device)
    
    optimizer = optim.Adam(
        model.parameters(), 
        lr=float(tcfg["learning_rate"]), 
        weight_decay=float(tcfg["weight_decay"])
    )
    loss_type = tcfg.get("loss_type", "focal")
    if loss_type == "focal":
        gamma_val = tcfg.get("focal_gamma", 2.0)
        criterion = ManualFocalLoss(gamma=gamma_val, ignore_index=IGNORE_INDEX)
        print(f"Using Manual Focal Loss (Gamma={gamma_val})")
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        print("Using Standard Cross-Entropy Loss")    
        
    best_miou = 0.0

    #  Dictionary to hold historical metrics for graphing
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_miou": []
    }

    print(f"Starting training on {device} for {num_epochs} epochs...")

    for epoch in range(1, num_epochs + 1):
        # ─── Training Phase ──────────────────────────────────────────
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = train_loss / len(train_loader)

        # ─── Validation Phase ────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        conf_matrix = np.zeros((cfg["model"]["num_classes"], cfg["model"]["num_classes"]))

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [Val]  ")
            for imgs, labels in pbar_val:
                imgs, labels = imgs.to(device), labels.to(device)
                
                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                batch_conf = calculate_confusion_matrix(logits, labels, cfg["model"]["num_classes"])
                conf_matrix += batch_conf

        avg_val_loss = val_loss / len(val_loader)
        val_miou, _ = compute_miou_from_confusion(conf_matrix)

        #  Record current epoch statistics into history arrays
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_miou"].append(val_miou)

        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val mIOU: {val_miou:.4f}")

        # ─── Checkpointing ───────────────────────────────────────────
        if cfg["logging"]["save_best"] and val_miou > best_miou:
            best_miou = val_miou
            save_path = os.path.join(save_dir, "best_unet.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_miou': best_miou,
                'config': cfg['model'],
                'history': history  # ⬅️ Save history inside the checkpoint too!
            }, save_path)
            print(f" Best model saved with mIOU: {best_miou:.4f}")

    #  Training Finished: Plot and save curves before exiting
    save_metrics_plots(history, save_dir)
    print("Training complete.")