"""
Entry point that runs the full pipeline for the ViT model configured in
config/config.yaml:
    1. build dataloaders (downloads CIFAR-10 on first run)
    2. build the ViT model
    3. train it, saving the loss/accuracy curves required by section 1
    4. reload the best (highest val-accuracy) checkpoint
    5. evaluate it on the test set
    6. generate the CLS attention-map figures required by section 2-b

Everything -- model size, training schedule, and the run name used to name
all output files -- comes from config/config.yaml. There are no
command-line arguments: to change anything, edit the YAML file (e.g. copy
it to config/config_embed64.yaml with a different run_name for the
section-2.2 experiments) and point CONFIG_PATH below at it.

Usage (from the project root, `homework_code/`):
    python scripts/main.py
"""

import os
import sys

import yaml
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.append(PROJECT_ROOT)   # so `data.*`, `models.*`, `utils.*` are importable
sys.path.append(SCRIPT_DIR)     # so `train` / `evaluate` are importable directly

from data.data_loader import get_dataloaders, set_seed
from models.model import build_model
from train import train_model
from evaluate import evaluate_model, generate_attention_maps

# Only place that needs editing if you want to point at a different config file.
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    run_name = cfg.get("run_name", "base")
    set_seed(cfg.get("seed", 42))

    print(f"== run: {run_name} ==")
    print(f"== building dataloaders (downloading CIFAR-10 to {cfg['data']['data_dir']} if needed) ==")
    train_loader, val_loader, test_loader, classes = get_dataloaders(cfg)
    print(f"classes: {classes}")

    print("== building model ==")
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_params:,}")

    print("== training ==")
    model, history, ckpt_path = train_model(
        cfg, model=model, train_loader=train_loader, val_loader=val_loader, run_name=run_name
    )
    print(f"best checkpoint saved to: {ckpt_path}")

    # `model` is left in whatever state the *last* epoch produced, which is
    # not necessarily the best one. Reload the best (by val accuracy)
    # checkpoint so the reported test metrics AND the attention maps below
    # both reflect the best model from this run, not just its final epoch.
    print(f"== reloading best checkpoint ({ckpt_path}) ==")
    device = next(model.parameters()).device
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    print("== evaluating on test set ==")
    evaluate_model(cfg, model=model, test_loader=test_loader)

    print("== generating attention maps (section 2-b) ==")
    generate_attention_maps(cfg, model=model, test_loader=test_loader, run_name=run_name)

    print(f"== done. outputs saved under outputs/plots, outputs/attention_maps/{run_name}, "
          f"outputs/history, and {cfg['paths']['checkpoint_dir']} ==")


if __name__ == "__main__":
    main()
