"""
scripts/main.py
───────────────
Main entry point to execute the deep learning pipeline.

Operation Modes:
  - "single" : Trains using the exact parameters currently saved in config.yaml.
  - "auto4"  : Automatically loops through the 4 combinations of upsample_mode 
               and skip_connections required for Question 1.4.
"""

import os
import sys
import yaml
import torch
import random
import numpy as np
import copy

# Adjust imports based on directory structure
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloader import get_dataloaders
from models.model import build_model_from_config
from scripts.train import train_model

# ═══════════════════════════════════════════════════════════════════════════
# Execution Configuration
# ═══════════════════════════════════════════════════════════════════════════
RUN_MODE = "single"  # Set to "single" or "auto4"
CONFIG_PATH = os.path.join("config", "config.yaml")

def set_seed(seed: int):
    """Ensure reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_single(cfg: dict, train_loader, val_loader):
    """Run a single training session based on the provided config."""
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    
    mode = mcfg["upsample_mode"]
    skip_str = "with_skip" if mcfg["skip_connections"] else "no_skip"
    bn_str = "with_bn" if mcfg.get("use_bn", False) else "no_bn"
    
    #  NEW: Extract loss string to separate files
    loss_str = tcfg.get("loss_type", "focal")

    if loss_str == "focal":
        gamma_val = tcfg.get("focal_gamma", 2.0)
        loss_str = f"focal_gamma{gamma_val}"
        
    original_save_dir = cfg["logging"]["save_dir"]
    # unique_folder_name now looks like: bilinear_with_skip_with_bn_focal
    unique_folder_name = f"{mode}_{skip_str}_{bn_str}_{loss_str}"
    cfg["logging"]["save_dir"] = os.path.join(original_save_dir, unique_folder_name)
    print("\n Building Model (Single Mode)...")
    model = build_model_from_config(cfg)
    
    mcfg = cfg["model"]
    print(f"   Upsample Mode    : {mcfg['upsample_mode']}")
    print(f"   Skip Connections : {'Enabled' if mcfg['skip_connections'] else 'Disabled'}")
    print(f"   Loss Function    : {loss_str.upper()}")
    print(f"   Batch Norm       : {'Enabled' if mcfg['use_bn'] else 'Disabled'}")
    
    print("\n Starting Training Loop...")
    train_model(model, train_loader, val_loader, cfg)

def run_auto_q1_4(base_cfg: dict, train_loader, val_loader):
    """
    Automate the 4 training states required for Question 1.4.
    Iterates through (bilinear, convtranspose) x (skip=True, skip=False).
    """
    print("\n Initiating Automated Q1.4 Ablation Study...")
    
    upsample_modes = ["bilinear", "convtranspose"]
    skip_states = [True, False]
    
    original_save_dir = base_cfg["logging"]["save_dir"]

    run_number = 1
    for mode in upsample_modes:
        for skip in skip_states:
            print("=" * 60)
        
            print(f" RUN {run_number}/4: Mode = {mode} | Skip Connections = {skip}")
            print("=" * 60)
            
            # Deep copy to avoid mutating the base config for future loops
            run_cfg = copy.deepcopy(base_cfg)
            
            # Update configuration for this specific run
            run_cfg["model"]["upsample_mode"] = mode
            run_cfg["model"]["skip_connections"] = skip
            
            # Modify save directory so checkpoints don't overwrite each other
            skip_str = "with_skip" if skip else "no_skip"
            run_cfg["logging"]["save_dir"] = os.path.join(
                original_save_dir, f"q1_4_{mode}_{skip_str}"
            )
            
            # Build and train
            model = build_model_from_config(run_cfg)
            train_model(model, train_loader, val_loader, run_cfg)
            
            run_number += 1

def main():
    print("=" * 60)
    print(" Initializing Football Segmentation Pipeline")
    print("=" * 60)

    # 1. Load base configuration and set global seed
    cfg = load_config(CONFIG_PATH)
    set_seed(cfg["training"]["seed"])

    # 2. Build DataLoaders (done once, shared across all runs to save time)
    print("\n Loading Data...")
    train_loader, val_loader = get_dataloaders(cfg)

    # 3. Execute requested mode
    if RUN_MODE.lower() == "single":
        run_single(cfg, train_loader, val_loader)
    elif RUN_MODE.lower() == "auto4":
        # Force Batch Norm to False to strictly comply with Q 1.4 (Q 1.6 introduces BN)
        cfg["model"]["use_bn"] = False 
        run_auto_q1_4(cfg, train_loader, val_loader)
    else:
        raise ValueError(f"Unknown RUN_MODE: {RUN_MODE}. Use 'single' or 'auto4'.")

if __name__ == "__main__":
    main()