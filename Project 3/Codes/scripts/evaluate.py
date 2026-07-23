"""
scripts/evaluate.py
───────────────────
Loads saved models, runs inference on fixed validation samples, and 
constructs comparative [Image | Ground Truth | Prediction] figures.
"""

import os
import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF

# Adjust imports based on directory structure
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloader import get_dataloaders
from models.model import UNet

# ═══════════════════════════════════════════════════════════════════════════
# Visualization Helpers
# ═══════════════════════════════════════════════════════════════════════════

# A distinct, bright color palette for the 9 unified classes
CLASS_COLORS = np.array([
    [0, 0, 0],         # 0: Background (Black)
    [34, 139, 34],     # 1: Field (Forest Green)
    [220, 20, 60],     # 2: Player (Crimson Red)
    [0, 191, 255],     # 3: Goalkeeper (Deep Sky Blue)
    [255, 215, 0],     # 4: Referee (Gold)
    [255, 255, 255],   # 5: Ball (White)
    [169, 169, 169],   # 6: Goal Bar (Dark Gray)
    [138, 43, 226],    # 7: Advertisement (Blue Violet)
    [255, 140, 0],     # 8: Audience (Dark Orange)
], dtype=np.uint8)

UNIFIED_CLASSES = [
    "Background", "Field", "Player", "Goalkeeper", "Referee", 
    "Ball", "Goal Bar", "Advertisement", "Audience"
]

def decode_mask(mask_tensor: torch.Tensor) -> np.ndarray:
    """Converts a 2D label tensor (H, W) into an RGB image (H, W, 3)."""
    mask_np = mask_tensor.cpu().numpy()
    
    # Handle the IGNORE_INDEX (255) by treating it as background (0) for plotting
    mask_np[mask_np == 255] = 0 
    
    # Advanced NumPy indexing to map class integers directly to RGB values
    rgb_mask = CLASS_COLORS[mask_np]
    return rgb_mask

def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Reverses ImageNet normalization to make the image viewable."""
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    
    img_np = img_tensor.cpu().numpy()
    img_np = (img_np * std) + mean
    img_np = np.clip(img_np, 0, 1)  # Ensure values are between 0 and 1
    
    # Convert from (C, H, W) to (H, W, C) for Matplotlib
    return np.transpose(img_np, (1, 2, 0))

# ═══════════════════════════════════════════════════════════════════════════
# Evaluation Core
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_and_plot(
    checkpoint_path: str, 
    val_dataset: torch.utils.data.Dataset, 
    sample_indices: list,
    device: torch.device
):
    """Loads a model from a checkpoint, evaluates specific images, and saves plots."""
    
    print(f"\n🔍 Evaluating model from: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        print(f"   [Error] Checkpoint not found: {checkpoint_path}")
        return

    # 1. Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mcfg = checkpoint['config']
    
    # 2. Reconstruct Model architecture exactly as it was saved
    model = UNet(
        in_channels=3,
        num_classes=mcfg['num_classes'],
        features=[mcfg['base_channels'], mcfg['base_channels']*2, 
                  mcfg['base_channels']*4, mcfg['base_channels']*8],
        upsample_mode=mcfg['upsample_mode'],
        skip_connections=mcfg['skip_connections'],
        use_bn=mcfg.get('use_bn', False)
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    save_dir = os.path.dirname(checkpoint_path)

    # Create a custom legend for the plot
    legend_patches = [mpatches.Patch(color=CLASS_COLORS[i]/255.0, label=UNIFIED_CLASSES[i]) 
                      for i in range(len(UNIFIED_CLASSES))]

    # 3. Evaluate selected samples
    with torch.no_grad():
        for idx in sample_indices:
            # We index directly into the dataset to guarantee identical images
            img_tensor, true_mask_tensor = val_dataset[idx]
            
            # Add batch dimension: (C, H, W) -> (1, C, H, W)
            img_batch = img_tensor.unsqueeze(0).to(device)
            
            # Run inference
            logits = model(img_batch)
            pred_mask_tensor = logits.argmax(dim=1).squeeze(0)  # Remove batch dim
            
            # Prepare visuals
            img_vis = denormalize(img_tensor)
            true_vis = decode_mask(true_mask_tensor)
            pred_vis = decode_mask(pred_mask_tensor)
            
            # 4. Plotting
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(f"Validation Sample #{idx} | mIOU recorded at save: {checkpoint['val_miou']:.4f}", 
                         fontsize=14, fontweight='bold')
            
            axs[0].imshow(img_vis)
            axs[0].set_title("Original Image")
            axs[0].axis("off")
            
            axs[1].imshow(true_vis)
            axs[1].set_title("Ground Truth Mask")
            axs[1].axis("off")
            
            axs[2].imshow(pred_vis)
            axs[2].set_title("Model Prediction")
            axs[2].axis("off")
            
            # Add legend to the far right
            fig.legend(handles=legend_patches, loc='center right', bbox_to_anchor=(1.12, 0.5), title="Classes")
            
            plt.tight_layout()
            
            # Save the figure inside the model's folder
            save_path = os.path.join(save_dir, f"evaluation_sample_{idx}.png")
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
            
            print(f"   ✅ Saved: {save_path}")

def main():
    # 1. Load Base Config to initialize Datasets
    config_path = os.path.join("config", "config.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    
    print("📦 Loading Validation Dataset...")
    # Get both loaders, but we only extract the val_dataset directly from the val_loader
    _, val_loader = get_dataloaders(cfg)
    val_dataset = val_loader.dataset
    
    # 🌟 Pick specific fixed indices to test ALL models against
    # Assuming validation set has ~20 images (10% of 200), we pick indices scattered across both DS1 and DS2
    target_samples = [2, 10, 15, 18] 
    print(f"🎯 Evaluating on fixed validation indices: {target_samples}")

    # 2. Define the models we want to evaluate
    base_save_dir = cfg["logging"]["save_dir"]
    
    # You can list the specific folders you generated during Question 1.4 here:
    model_folders = [
        "bilinear_noskip",
        "bilinear_skip",
        "convT_noskip",
        "convT_skip",
        "convT_skip_bn",
        "convtranspose_with_skip_with_bn_focal_gamma2.0"
    ]
    
    # 3. Loop through all models and run evaluation
    for folder in model_folders:
        checkpoint_path = os.path.join(base_save_dir, folder, "best_unet.pth")
        evaluate_and_plot(checkpoint_path, val_dataset, target_samples, device)
        
    print("\n🎉 All evaluations complete! Check the respective model folders for the images.")

if __name__ == "__main__":
    main()