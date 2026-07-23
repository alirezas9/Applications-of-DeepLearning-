"""
Evaluates a trained ViT checkpoint on the CIFAR-10 test set (loss/accuracy,
as required at the end of section 1) and produces the CLS-attention-map
figures required by section 2-b.
"""

import os
import sys

import yaml
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_loader import get_dataloaders
from models.model import build_model
from utils.metrics import AverageMeter, accuracy
from utils.visualization import plot_attention_maps


def evaluate_model(cfg, model=None, test_loader=None, checkpoint_path=None, device=None):
    """
    Runs the test set through the model and reports loss / accuracy.
    If `model` is None, builds one from `cfg` and (optionally) loads weights
    from `checkpoint_path`.
    """
    train_cfg = cfg["train"]
    if device is None:
        device = train_cfg.get("device", "cuda")
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

    if test_loader is None:
        _, _, test_loader, _ = get_dataloaders(cfg)

    if model is None:
        model = build_model(cfg)
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()

    with torch.no_grad():
        for images, targets in test_loader:
            images, targets = images.to(device), targets.to(device)
            logits, _ = model(images)
            loss = criterion(logits, targets)
            loss_meter.update(loss.item(), targets.size(0))
            acc_meter.update(accuracy(logits, targets), targets.size(0))

    print(f"[test] loss {loss_meter.avg:.4f}  accuracy {acc_meter.avg:.4f}")
    return loss_meter.avg, acc_meter.avg


def generate_attention_maps(cfg, model, test_loader=None, device=None, run_name="base"):
    """Section 2-b: CLS attention maps for `attention_vis.num_samples` test images."""
    data_cfg = cfg["data"]
    vis_cfg = cfg["attention_vis"]
    paths_cfg = cfg["paths"]

    if device is None:
        device = cfg["train"].get("device", "cuda")
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

    if test_loader is None:
        _, _, test_loader, _ = get_dataloaders(cfg)

    images, _ = next(iter(test_loader))
    images = images[: vis_cfg.get("num_samples", 2)]

    save_dir = os.path.join(paths_cfg["attention_dir"], run_name)
    plot_attention_maps(
        model=model,
        images=images,
        mean=data_cfg.get("normalize_mean", [0.4914, 0.4822, 0.4465]),
        std=data_cfg.get("normalize_std", [0.2470, 0.2435, 0.2616]),
        layers=vis_cfg.get("layers", [1, 2, 4]),
        head_index=vis_cfg.get("head_index", 0),
        save_dir=save_dir,
        device=device,
        file_prefix=run_name,
    )


if __name__ == "__main__":
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.yaml"
    )
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    run_name = cfg.get("run_name", "base")
    ckpt_path = os.path.join(cfg["paths"]["checkpoint_dir"], f"{run_name}_best.pt")

    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    evaluate_model(cfg, model=model)
    generate_attention_maps(cfg, model=model, run_name=run_name)
