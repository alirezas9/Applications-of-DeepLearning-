"""
data/data_loader.py
───────────────────
Data loading and preprocessing for football semantic segmentation.

Two independently labelled football-match datasets are combined into a
single, unified 9-class label space and served as standard PyTorch
DataLoaders.

Dataset 1  (Kaggle / hasibhaque)
  Structure : dataset1/images/   +   dataset1/masks/
  Masks     : 3-channel RGB PNG
  Labels    : CSV file mapping class name ↔ RGB colour

Dataset 2  (ACME AI / Kaggle sadhliroomyprime – UEFA Supercup 2017)
  Structure : dataset2/images/  ← raw frames AND *_fuse.png masks together
  Masks     : 4-channel RGBA PNG  →  alpha channel is dropped (see Q 1-1)
  Labels    : defined by ACME AI documentation (hardcoded below)

Unified label space  (9 classes, index 0-8):
  0 Background   1 Field/Ground  2 Player       3 Goalkeeper
  4 Referee      5 Ball          6 Goal Bar     7 Advertisement
  8 Audience+Staff (merged – Staff is absent in DS1)
"""

import csv
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torchvision.transforms.functional as TF


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Unified label space
# ═══════════════════════════════════════════════════════════════════════════

UNIFIED_CLASSES: List[str] = [
    "Background",    # 0  ← DS1: Background              | DS2: (none – unlabelled pixels)
    "Field",         # 1  ← DS1: Field                   | DS2: Ground
    "Player",        # 2  ← DS1: Team 1 + Team 2         | DS2: Team A (black) + Team B (red)
    "Goalkeeper",    # 3  ← DS1: GK 1 + GK 2             | DS2: GK A (red) + GK B (black)
    "Referee",       # 4  ← DS1: Referee                  | DS2: Referee
    "Ball",          # 5  ← DS1: Football                 | DS2: Ball
    "Goal Bar",      # 6  ← DS1: Goal Bar                 | DS2: Goal Bar
    "Advertisement", # 7  ← DS1: Advertisement            | DS2: Advertisement
    "Audience",      # 8  ← DS1: Spectators               | DS2: Audience + Coaches & Officials
]
NUM_CLASSES: int = len(UNIFIED_CLASSES)
IGNORE_INDEX: int = 255   # pixels with unrecognised colours – ignored by loss


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Colour ↔ unified-class look-up tables
#
#     Q 1-1 note – merging team classes:
#       YES, this is necessary.  Each dataset uses arbitrary team labels
#       (Team 1/2 vs Team A/B) that cannot be semantically aligned across
#       games.  Merging them into a single "Player" class makes the label
#       space consistent and improves cross-dataset generalisation.
#       The same logic applies to goalkeepers.
#
#     Q 1-1 note – 4th channel in DS2 masks:
#       The 4th channel is the ALPHA (transparency) channel of an RGBA image.
#       It encodes per-pixel opacity and carries no class information.
#       It is dropped before colour lookup (see FootballDataset2.__getitem__).
# ═══════════════════════════════════════════════════════════════════════════

# ── Dataset 1 (11 DS-specific classes → 9 unified) ───────────────────────
# Colours verified against the actual 'Labels and Colors.csv' file.
# CSV columns: Label, color_rgb  (e.g. "Advertisement", "237,34,236")
DS1_COLOR_TO_UNIFIED: Dict[Tuple[int, int, int], int] = {
    (237,  34, 236): 7,   # Advertisement → Advertisement
    (201, 158,  74): 1,   # Field         → Field
    ( 96,  32, 192): 5,   # Football      → Ball
    ( 89, 134, 179): 6,   # Goal Bar      → Goal Bar
    (153, 223, 219): 3,   # Goalkeeper 1  → Goalkeeper
    (255, 106,  77): 3,   # Goalkeeper 2  → Goalkeeper  ← merged
    ( 22, 100, 252): 4,   # Referee       → Referee
    (143, 182,  45): 8,   # Spectators    → Audience
    ( 38, 198, 129): 2,   # Team 1        → Player
    ( 27, 154, 218): 2,   # Team 2        → Player      ← merged
    (  0,   0,   0): 0,   # Background    → Background
}

# Name-based fallback for CSV parsing (lowercase keys)
DS1_NAME_TO_UNIFIED: Dict[str, int] = {
    "background":    0,
    "field":         1,
    "team 1":        2,  "team 2":        2,
    "goalkeeper 1":  3,  "goalkeeper 2":  3,
    "referee":       4,
    "football":      5,
    "goal bar":      6,
    "advertisement": 7,
    "spectators":    8,
}

# ── Dataset 2 (11 DS-specific classes → 9 unified) ───────────────────────
# Colours are the actual PNG pixel values in the fuse mask files.
# These are the original PDF colors for DS2, confirmed as the correct
# fuse-mask palette (the ACME AI JSON category colors are different and
# only used internally by their annotation tool).
#
# Mapping confirmed by the course assignment:
#   [0,0,0]       → 0  Background
#   [27,71,151]   → 7  Advertisement
#   [111,48,253]  → 8  Audience (Coaches & Officials merged here)
#   [137,126,126] → 1  Field / Ground
#   [201,19,223]  → 5  Ball
#   [238,171,171] → 4  Referee
#   [254,233,3]   → 2  Player (black team / Team A)
#   [255,0,29]    → 6  Goal Bar
#   [255,159,0]   → 3  Goalkeeper (red team / GK A)
#   [255,160,1]   → 2  Player (red team / Team B)       ← merged with Player
#   [255,235,0]   → 3  Goalkeeper (black team / GK B)   ← merged with Goalkeeper
DS2_COLOR_TO_UNIFIED: Dict[Tuple[int, int, int], int] = {
    (  0,   0,   0): 0,   # Background                  → Background
    ( 27,  71, 151): 7,   # Advertisement               → Advertisement
    (111,  48, 253): 8,   # Audience / Coaches & Offic. → Audience  ← merged
    (137, 126, 126): 1,   # Ground                      → Field
    (201,  19, 223): 5,   # Ball                        → Ball
    (238, 171, 171): 4,   # Referee                     → Referee
    (254, 233,   3): 2,   # Team A (black)              → Player
    (255,   0,  29): 6,   # Goal Bar                    → Goal Bar
    (255, 159,   0): 3,   # Goalkeeper A (red)          → Goalkeeper
    (255, 160,   1): 2,   # Team B (red)                → Player    ← merged
    (255, 235,   0): 3,   # Goalkeeper B (black)        → Goalkeeper← merged
}


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Core helper: RGB mask → class-index mask
# ═══════════════════════════════════════════════════════════════════════════

def rgb_to_label(
    mask_rgb: np.ndarray,
    color_to_class: Dict[Tuple[int, int, int], int],
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """
    Optimized: Converts 3-channel RGB to a single 24-bit integer array for 
    blazing fast vectorized lookups.
    """
    H, W = mask_rgb.shape[:2]
    
    # Compress (R, G, B) into a single unique integer: R*65536 + G*256 + B
    mask_1d = (
        mask_rgb[:, :, 0].astype(np.int32) * 65536 +
        mask_rgb[:, :, 1].astype(np.int32) * 256 +
        mask_rgb[:, :, 2].astype(np.int32)
    )
    
    label = np.full((H, W), fill_value=ignore_index, dtype=np.int64)
    
    # Do the same math for the dictionary keys and apply
    for rgb, cls_idx in color_to_class.items():
        color_1d = rgb[0] * 65536 + rgb[1] * 256 + rgb[2]
        label[mask_1d == color_1d] = cls_idx
        
    return label

# ═══════════════════════════════════════════════════════════════════════════
# 4.  DS1 CSV parser
# ═══════════════════════════════════════════════════════════════════════════

def parse_ds1_csv(csv_path: str) -> Dict[Tuple[int, int, int], int]:
    """
    Parse Dataset-1's 'Labels and Colors.csv' and return a verified
    colour → unified-class-index mapping.

    Expected CSV format (from the actual file):
        Label      , color_rgb
        Advertisement, 237,34,236
        Field        , 201,158,74
        ...

    The colour values are a bare "R,G,B" string (no parentheses).
    Also handles the alternate formats:
      - Separate R, G, B columns
      - "(R, G, B)" string under a 'color' or 'colour' column

    Unrecognised label names are assigned IGNORE_INDEX and printed as a
    warning so they can be added to DS1_NAME_TO_UNIFIED if needed.

    Args:
        csv_path: absolute or relative path to the CSV file.

    Returns:
        color_map: dict  (R, G, B) → unified class index.
    """
    color_map: Dict[Tuple[int, int, int], int] = {}

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = [h.strip().lower() for h in (reader.fieldnames or [])]

        for row in reader:
            row_clean = {k.strip().lower(): v.strip() for k, v in row.items()}
            label_name = row_clean.get("label", "").lower().strip()

            # ── parse colour (three supported formats) ────────────────
            if all(c in headers for c in ("r", "g", "b")):
                # Format A: separate R, G, B columns
                rgb: Tuple[int, ...] = (
                    int(row_clean["r"]),
                    int(row_clean["g"]),
                    int(row_clean["b"]),
                )
            elif "color_rgb" in headers:
                # Format B (actual DS1 CSV): bare "R,G,B" string
                # e.g.  "237,34,236"
                nums = [int(x.strip()) for x in row_clean["color_rgb"].split(",")]
                rgb = tuple(nums[:3])
            elif "color" in headers or "colour" in headers:
                # Format C: "(R, G, B)" string
                raw = row_clean.get("color", row_clean.get("colour", ""))
                nums = [int(x) for x in raw.strip("()[] ").split(",")]
                rgb = tuple(nums[:3])
            else:
                print(f"[DS1 CSV] Unrecognised format – headers: {reader.fieldnames}")
                break

            # ── map to unified class ──────────────────────────────────
            unified_idx = DS1_NAME_TO_UNIFIED.get(label_name, IGNORE_INDEX)
            if unified_idx == IGNORE_INDEX:
                print(f"[DS1 CSV] ⚠ Unknown label '{label_name}' → assigned IGNORE")
            color_map[rgb] = unified_idx

    print(f"[DS1 CSV] Loaded {len(color_map)} label-colour pairs from {csv_path}")
    return color_map


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Dataset 1  (separate images/ and masks/ folders)
# ═══════════════════════════════════════════════════════════════════════════

class FootballDataset1(Dataset):
    """
    PyTorch Dataset for Dataset 1.

    Image-mask pairs are located in parallel folders:
        <root>/images/<name>.png   ↔   <root>/masks/<name>.png

    Args:
        pairs      : list of (image_path, mask_path) Path pairs.
        img_size   : (H, W) target size; images use BILINEAR, masks NEAREST.
        augment    : if True, apply random horizontal flip (same flip to
                     both image and mask for spatial consistency).
        color_map  : override the default DS1_COLOR_TO_UNIFIED mapping
                     (e.g. one built from the CSV file).
    """

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        img_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        color_map: Optional[Dict] = None,
    ) -> None:
        self.pairs     = pairs
        self.img_size  = img_size
        self.augment   = augment
        self.color_map = color_map if color_map is not None else DS1_COLOR_TO_UNIFIED

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, msk_path = self.pairs[idx]

        # ── load & resize image (bilinear for natural appearance) ─────
        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)

        # ── load & resize mask (nearest-neighbour to preserve colours) ─
        mask_pil = Image.open(msk_path).convert("RGB")
        mask_pil = mask_pil.resize(
            (self.img_size[1], self.img_size[0]), Image.NEAREST
        )
        label = rgb_to_label(np.array(mask_pil, dtype=np.uint8), self.color_map)

        # ── spatial augmentation (applied identically to img + mask) ──
        if self.augment and random.random() > 0.5:
            image = TF.hflip(image)
            label = np.fliplr(label).copy()

        # ── to tensor + ImageNet normalisation ────────────────────────
        img_t = TF.normalize(
            TF.to_tensor(image),                 # (3, H, W) float32 [0, 1]
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        )
        lbl_t = torch.from_numpy(label).long()   # (H, W) int64
        return img_t, lbl_t


def build_dataset1_pairs(root: str) -> List[Tuple[Path, Path]]:
    """
    Scan dataset1/ and return matched (image_path, mask_path) pairs.

    Expects:
        <root>/images/*.png   – raw frames
        <root>/masks/*.png    – corresponding segmentation masks
    Filenames must match exactly between the two folders.

    Args:
        root: path to the dataset1/ directory.

    Returns:
        List of (img_path, msk_path) Path pairs, sorted by filename.
    """
    root    = Path(root)
    img_dir = root / "images"
    msk_dir = root / "masks"

    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(img_dir.glob("*.png")):
        msk_path = msk_dir / img_path.name
        if msk_path.exists():
            pairs.append((img_path, msk_path))
        else:
            print(f"[DS1] ⚠  No mask found for {img_path.name}")

    print(f"[DS1] {len(pairs)} image-mask pairs loaded.")
    return pairs


# ═══════════════════════════════════════════════════════════════════════════
# 6.  Dataset 2  (images + *_fuse.png masks in the same folder)
# ═══════════════════════════════════════════════════════════════════════════

class FootballDataset2(Dataset):
    """
    PyTorch Dataset for Dataset 2 (ACME AI / UEFA Supercup 2017).

    Raw frames and fuse masks share the same images/ folder.
    Mask files are identified by the '_fuse' suffix in their stem.

    The masks are 4-channel RGBA PNGs.  The 4th channel is the ALPHA
    (transparency) channel — it encodes per-pixel opacity and carries no
    semantic class information.  It is discarded before the colour lookup.

    Args:
        pairs    : list of (image_path, mask_path) Path pairs.
        img_size : (H, W) target size.
        augment  : if True, apply random horizontal flip.
    """

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        img_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
    ) -> None:
        self.pairs    = pairs
        self.img_size = img_size
        self.augment  = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, msk_path = self.pairs[idx]

        # ── load & resize image ────────────────────────────────────────
        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)

        # ── load mask: drop alpha if RGBA → RGB ───────────────────────
        # Fuse masks are RGBA PNGs; the 4th channel is the alpha (transparency)
        # channel — it carries no class information and is discarded.
        # We use np.array directly to handle both RGBA (4-ch) and RGB (3-ch) masks.
        mask_arr = np.array(Image.open(msk_path), dtype=np.uint8)
        mask_rgb = mask_arr[:, :, :3]   # safe for both (H,W,3) and (H,W,4)

        mask_pil = Image.fromarray(mask_rgb).resize(
            (self.img_size[1], self.img_size[0]), Image.NEAREST
        )
        label = rgb_to_label(np.array(mask_pil, dtype=np.uint8), DS2_COLOR_TO_UNIFIED)

        # ── spatial augmentation ───────────────────────────────────────
        if self.augment and random.random() > 0.5:
            image = TF.hflip(image)
            label = np.fliplr(label).copy()

        # ── to tensor + ImageNet normalisation ────────────────────────
        img_t = TF.normalize(
            TF.to_tensor(image),
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        )
        lbl_t = torch.from_numpy(label).long()
        return img_t, lbl_t


def build_dataset2_pairs(root: str) -> List[Tuple[Path, Path]]:
    """
    Scan dataset2/images/, pairing *___fuse.png masks with their raw frames.

    Actual naming convention in this dataset:
        mask  →  Frame 1  (1).jpg___fuse.png
        image →  Frame 1  (1).jpg

    The mask name is  <original_image_filename> + "___fuse.png"  (triple underscore).
    The image file keeps its original extension (typically .jpg).

    Args:
        root: path to the dataset2/ directory.

    Returns:
        List of (img_path, msk_path) Path pairs.
    """
    root    = Path(root)
    img_dir = root / "images"

    FUSE_SUFFIX = "___fuse.png"   # triple underscore – the actual DS2 convention

    pairs: List[Tuple[Path, Path]] = []
    for msk_path in sorted(img_dir.glob("*_fuse.png")):
        if not msk_path.name.endswith(FUSE_SUFFIX):
            continue  # skip any file that ends with _fuse.png but not ___fuse.png
        # Strip the fuse suffix to recover the original image filename
        # e.g.  "Frame 1  (1).jpg___fuse.png"  →  "Frame 1  (1).jpg"
        img_name = msk_path.name[: -len(FUSE_SUFFIX)]
        img_path = img_dir / img_name
        if img_path.exists():
            pairs.append((img_path, msk_path))
        else:
            print(f"[DS2] ⚠  No image found for mask {msk_path.name}")

    print(f"[DS2] {len(pairs)} image-mask pairs loaded.")
    return pairs


# ═══════════════════════════════════════════════════════════════════════════
# 7.  Train / validation split
# ═══════════════════════════════════════════════════════════════════════════

def split_pairs(
    pairs: List,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List, List]:
    """
    Reproducibly split a list of (img, msk) pairs into train and val sets.

    Splitting is done per-dataset before combining so that both datasets are
    always represented in the validation set (as required by Q 1-1).

    Args:
        pairs     : list of Path pairs for one dataset.
        val_ratio : fraction of samples reserved for validation (default 10%).
        seed      : random seed for reproducibility.

    Returns:
        (train_pairs, val_pairs)
    """
    pairs = list(pairs)
    rng   = random.Random(seed)
    rng.shuffle(pairs)
    n_val = max(1, round(len(pairs) * val_ratio))
    return pairs[n_val:], pairs[:n_val]


# ═══════════════════════════════════════════════════════════════════════════
# 8.  Public DataLoader factory
# ═══════════════════════════════════════════════════════════════════════════

def get_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader]:
    """
    Build and return (train_loader, val_loader) by combining both datasets.

    The split is performed independently per dataset so that both appear in
    the validation set.  The two training sets and two validation sets are
    then concatenated with ConcatDataset.

    Args:
        cfg: full config dict loaded from config/config.yaml.

    Returns:
        (train_loader, val_loader)  – standard PyTorch DataLoaders.
    """
    dcfg = cfg["data"]
    tcfg = cfg["training"]

    img_size  = tuple(dcfg["image_size"])       # (256, 256)
    val_ratio = tcfg["val_split"]               # 0.1
    seed      = tcfg["seed"]
    batch     = tcfg["batch_size"]
    n_workers = tcfg.get("num_workers", 0)

    # ── Dataset 1 ──────────────────────────────────────────────────────
    ds1_all = build_dataset1_pairs(dcfg["dataset1_path"])

    # Prefer CSV-based colour map when the file exists
    csv_file = dcfg.get("dataset1_csv", "")
    csv_path = os.path.join(dcfg["dataset1_path"], csv_file)
    ds1_color_map = parse_ds1_csv(csv_path) if csv_file and os.path.isfile(csv_path) \
                    else None   # falls back to hardcoded DS1_COLOR_TO_UNIFIED

    ds1_train_pairs, ds1_val_pairs = split_pairs(ds1_all, val_ratio, seed)
    ds1_train = FootballDataset1(ds1_train_pairs, img_size, augment=True,
                                  color_map=ds1_color_map)
    ds1_val   = FootballDataset1(ds1_val_pairs,   img_size, augment=False,
                                  color_map=ds1_color_map)

    # ── Dataset 2 ──────────────────────────────────────────────────────
    ds2_all = build_dataset2_pairs(dcfg["dataset2_path"])
    ds2_train_pairs, ds2_val_pairs = split_pairs(ds2_all, val_ratio, seed)
    ds2_train = FootballDataset2(ds2_train_pairs, img_size, augment=True)
    ds2_val   = FootballDataset2(ds2_val_pairs,   img_size, augment=False)

    # ── Combine both datasets ──────────────────────────────────────────
    train_dataset = ConcatDataset([ds1_train, ds2_train])
    val_dataset   = ConcatDataset([ds1_val,   ds2_val])

    print(
        f"\n[Data] Train : {len(train_dataset):4d} samples  "
        f"({len(ds1_train)} DS1 + {len(ds2_train)} DS2)"
    )
    print(
        f"[Data] Val   : {len(val_dataset):4d} samples  "
        f"({len(ds1_val)} DS1 + {len(ds2_val)} DS2)\n"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=n_workers,
        pin_memory=True,
        drop_last=True,          # avoids BatchNorm issues on tiny last batch
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


# ═══════════════════════════════════════════════════════════════════════════
# 9.  Quick sanity-check  (run this file directly to verify your dataset)
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    cfg_path = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    print("=" * 60)
    print("Sanity-checking data pipeline …")
    print("=" * 60)

    train_loader, val_loader = get_dataloaders(cfg)

    # Inspect one batch
    imgs, lbls = next(iter(train_loader))
    print(f"Image batch : {imgs.shape}  dtype={imgs.dtype}")
    print(f"Label batch : {lbls.shape}  dtype={lbls.dtype}")

    unique_classes = lbls[lbls != IGNORE_INDEX].unique().tolist()
    print(f"Classes in first batch : {unique_classes}")
    print(f"Class names            : {[UNIFIED_CLASSES[c] for c in unique_classes]}")
    print("\n✓ Data pipeline OK")