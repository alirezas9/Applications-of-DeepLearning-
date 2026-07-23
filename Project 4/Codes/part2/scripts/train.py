"""
Training / validation loop for the ViT model.

`train_model(cfg)` runs the full schedule and, at the end, saves:
  * the best checkpoint (by validation accuracy) under paths.checkpoint_dir
  * a JSON file with the per-epoch history under paths.history_dir
  * the loss/accuracy curves required by section 1 under paths.plots_dir
"""

import os
import sys
import json
import math
import time

import yaml
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import get_dataloaders
from models.model import build_model
from utils.metrics import AverageMeter, accuracy
from utils.visualization import plot_training_curves


def get_optimizer(model, train_cfg):
    name = train_cfg.get("optimizer", "adamw").lower()
    lr = train_cfg.get("lr", 5e-4)
    wd = train_cfg.get("weight_decay", 0.05)
    betas = tuple(train_cfg.get("betas", [0.9, 0.999]))

    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"unknown optimizer: {name}")


def get_scheduler(optimizer, train_cfg, steps_per_epoch):
    name = train_cfg.get("scheduler", "none").lower()
    if name == "none":
        return None

    epochs = train_cfg.get("epochs", 60)
    warmup_epochs = train_cfg.get("warmup_epochs", 0)
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = max(1, epochs * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, grad_clip=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)

            logits, _ = model(images)
            loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            batch_size = targets.size(0)
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy(logits, targets), batch_size)

    return loss_meter.avg, acc_meter.avg


def train_model(cfg, model=None, train_loader=None, val_loader=None, run_name="base"):
    """
    Trains a ViT model end-to-end.

    `model`, `train_loader`, `val_loader` can be passed in directly (useful
    for the section-2.2 experiments that reuse this function with a
    different model / image size); otherwise they are built from `cfg`.

    Returns: (trained model, history dict, path to the saved best checkpoint)
    """
    train_cfg = cfg["train"]
    paths_cfg = cfg["paths"]

    device = train_cfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        print("[info] CUDA not available, falling back to CPU.")
        device = "cpu"

    if train_loader is None or val_loader is None:
        train_loader, val_loader, _, _ = get_dataloaders(cfg)

    if model is None:
        model = build_model(cfg)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg.get("label_smoothing", 0.0))
    optimizer = get_optimizer(model, train_cfg)
    scheduler = get_scheduler(optimizer, train_cfg, steps_per_epoch=len(train_loader))

    epochs = train_cfg.get("epochs", 60)
    grad_clip = train_cfg.get("grad_clip", None)

    os.makedirs(paths_cfg["checkpoint_dir"], exist_ok=True)
    best_ckpt_path = os.path.join(paths_cfg["checkpoint_dir"], f"{run_name}_best.pt")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, scheduler, grad_clip
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        dt = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"epoch {epoch:3d}/{epochs} | "
            f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} | "
            f"{dt:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"model_state": model.state_dict(), "cfg": cfg, "epoch": epoch},
                best_ckpt_path,
            )

    os.makedirs(paths_cfg["history_dir"], exist_ok=True)
    history_path = os.path.join(paths_cfg["history_dir"], f"{run_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[saved] {history_path}")

    plot_path = os.path.join(paths_cfg["plots_dir"], f"{run_name}_loss_acc.png")
    plot_training_curves(history, plot_path, title_prefix=run_name)

    return model, history, best_ckpt_path


if __name__ == "__main__":
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml"
    )
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    train_model(cfg, run_name=cfg.get("run_name", "base"))
