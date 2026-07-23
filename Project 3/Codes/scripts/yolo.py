"""
scripts/yolo.py
───────────────
Q 1-8: Fine-tune YOLOv8n on the COCO8 dataset with the first 10 layers frozen.

Steps
-----
1. Load pre-trained YOLOv8n weights
2. Train 50 epochs on coco8.yaml — first 10 layers (backbone) frozen
3. Display the full 50-epoch loss/metric curves and analyse convergence
4. Pick one validation image, run inference, display bounding-box output

Run from inside homework_code/:
    python scripts/yolo.py

All outputs are saved to:
    models/saved_models/yolo/yolov8n_coco8/
"""

import csv
import os
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Configuration ──────────────────────────────────────────────────────────
EPOCHS    = 50
FREEZE    = 10              # freeze layers 0-9 (backbone); head stays trainable
DATA      = 'coco8.yaml'   # lightweight 8-image COCO subset shipped with ultralytics
IMG_SIZE  = 640
BATCH     = 2
SAVE_DIR  = os.path.join(ROOT, 'models', 'saved_models', 'yolo')
RUN_NAME  = 'yolov8n_coco8'


# ═══════════════════════════════════════════════════════════════════════════
# 1.  Training
# ═══════════════════════════════════════════════════════════════════════════

def train_yolo() -> Path:
    """
    Load YOLOv8n and fine-tune on coco8 with the first 10 layers frozen.

    Freezing rationale
    ------------------
    The first 10 layers form the lower backbone (feature extractor).
    They have already learned generic low-level features (edges, textures)
    from ImageNet/COCO pre-training, so we keep their weights fixed.
    Only the detection head (last layers) is updated, which:
      • significantly reduces the number of trainable parameters
      • prevents catastrophic forgetting of pre-trained representations
      • speeds up training and reduces overfitting on small datasets

    Returns
    -------
    run_dir: Path to the ultralytics output directory for this run.
    """
    from ultralytics import YOLO

    print('=' * 60)
    print(f'  Model   : YOLOv8n (pre-trained)')
    print(f'  Data    : {DATA}')
    print(f'  Epochs  : {EPOCHS}')
    print(f'  Freeze  : first {FREEZE} layers')
    print(f'  Save to : {SAVE_DIR}/{RUN_NAME}')
    print('=' * 60)

    model = YOLO('yolov8n.pt')   # downloads weights on first run

    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        freeze=FREEZE,
        project=SAVE_DIR,
        name=RUN_NAME,
        exist_ok=True,   # overwrite instead of creating run2/, run3/, …
        verbose=True,
        device='cpu',

        optimizer='Adam',  # Options: 'SGD', 'Adam', 'AdamW', 'RMSProp' or 'auto'
        lr0 = 1e-5,          # Initial learning rate (Default is 0.01)
        lrf=1e-5,
        weight_decay=1e-3 # Regularization to prevent overfitting on this tiny data
    )

    run_dir = Path(SAVE_DIR) / RUN_NAME
    print(f'\n[Train] Done.  Results in: {run_dir}')
    return run_dir


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Loss-curve visualisation
# ═══════════════════════════════════════════════════════════════════════════

def show_results_image(run_dir: Path) -> None:
    """
    Display the results.png ultralytics generates after training.
    It contains box/cls/dfl loss (train + val) and mAP curves for all epochs.
    """
    results_png = run_dir / 'results.png'
    if not results_png.exists():
        print(f'[Warning] results.png not found at {results_png}')
        return

    img = mpimg.imread(str(results_png))
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(
        f'YOLOv8n  –  {EPOCHS} epochs on {DATA}  |  freeze={FREEZE} layers',
        fontsize=13, fontweight='bold',
    )
    plt.tight_layout()
    out = run_dir / 'results_display.png'
    plt.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.show()
    print(f'[Plot] Saved → {out}')


def analyze_convergence(run_dir: Path) -> None:
    """
    Read results.csv, re-plot loss + mAP curves with annotations, and
    print a text summary of convergence behaviour.
    """
    csv_path = run_dir / 'results.csv'
    if not csv_path.exists():
        print(f'[Warning] results.csv not found at {csv_path}')
        return

    # ── Parse CSV ──────────────────────────────────────────────────────
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        rows   = [{k.strip(): v.strip() for k, v in row.items()}
                  for row in reader]

    keys   = list(rows[0].keys())
    epochs = [int(r['epoch']) for r in rows]

    def col(key_fragment: str) -> list:
        """Return float values for the first column whose name contains key_fragment."""
        match = next((k for k in keys if key_fragment.lower() in k.lower()), None)
        if match is None:
            return []
        return [float(r[match]) for r in rows]

    train_box = col('train/box_loss')
    val_box   = col('val/box_loss')
    train_cls = col('train/cls_loss')
    val_cls   = col('val/cls_loss')
    map50     = col('metrics/mAP50(B)')
    map5095   = col('metrics/mAP50-95(B)')

    # ── Plot ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Convergence Analysis – YOLOv8n on COCO8',
                 fontsize=13, fontweight='bold')

    def _plot(ax, train_vals, val_vals, title, ylabel):
        if train_vals:
            ax.plot(epochs, train_vals, label='Train', linewidth=1.8)
        if val_vals:
            ax.plot(epochs, val_vals,   label='Val',   linewidth=1.8, linestyle='--')
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.5)

    _plot(axes[0], train_box, val_box,  'Box Loss',      'Loss')
    _plot(axes[1], train_cls, val_cls,  'Class Loss',    'Loss')

    if map50:
        axes[2].plot(epochs, map50,   label='mAP@50',    linewidth=1.8, color='seagreen')
    if map5095:
        axes[2].plot(epochs, map5095, label='mAP@50-95', linewidth=1.8,
                     color='teal', linestyle='--')
    axes[2].set_title('mAP'); axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('mAP'); axes[2].set_ylim(0, 1)
    axes[2].legend(); axes[2].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out = run_dir / 'convergence_analysis.png'
    plt.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.show()

    # ── Text summary ───────────────────────────────────────────────────
    print('\n── Convergence Summary ─────────────────────────────────')
    if map50:
        best_ep  = epochs[map50.index(max(map50))]
        final_50 = map50[-1]
        print(f'  Best mAP@50        : {max(map50):.4f}  (epoch {best_ep})')
        print(f'  Final mAP@50       : {final_50:.4f}')
    if map5095:
        print(f'  Final mAP@50-95    : {map5095[-1]:.4f}')
    if train_box:
        drop = (train_box[0] - train_box[-1]) / train_box[0] * 100
        print(f'  Train box-loss drop: {train_box[0]:.4f} → {train_box[-1]:.4f}'
              f'  ({drop:.1f}% reduction)')
    if val_box and len(val_box) > 5:
        # check for overfitting: val loss rising in last 10 epochs?
        mid   = val_box[len(val_box) // 2]
        final = val_box[-1]
        trend = '↑ rising (possible overfitting)' if final > mid * 1.05 else '↓ stable / improving'
        print(f'  Val box-loss trend : {trend}')
    print('────────────────────────────────────────────────────────')
    print(f'[Analysis] Saved → {out}')


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Inference on one validation image
# ═══════════════════════════════════════════════════════════════════════════

def run_inference(run_dir: Path) -> None:
    """
    Load the best checkpoint, pick a random COCO8 validation image,
    run inference, and display the annotated result.
    """
    from ultralytics import YOLO

    best_weights = run_dir / 'weights' / 'best.pt'
    if not best_weights.exists():
        print(f'[Warning] best.pt not found at {best_weights}')
        return

    model = YOLO(str(best_weights))

    # ── Find COCO8 validation images ───────────────────────────────────
    # ultralytics downloads datasets to ~/datasets/ by default
    search_roots = [
        Path.home() / 'datasets',
        Path(ROOT) / 'datasets',
        Path('datasets'),
    ]
    val_dir = None
    for root in search_roots:
        candidate = root / 'coco8' / 'images' / 'val'
        if candidate.exists():
            val_dir = candidate
            break

    if val_dir is None:
        print('[Warning] COCO8 val images not found. Skipping inference demo.')
        return

    val_images = list(val_dir.glob('*.jpg')) + list(val_dir.glob('*.png'))
    if not val_images:
        print(f'[Warning] No images found in {val_dir}')
        return

    img_path = random.choice(val_images)
    print(f'\n[Inference] Image: {img_path.name}')

    # ── Run inference ──────────────────────────────────────────────────
    results = model.predict(source=str(img_path), conf=0.25, verbose=False, device='cpu')
    result  = results[0]

    # result.plot() returns a BGR numpy array → convert to RGB for matplotlib
    annotated = result.plot()[:, :, ::-1]

    # ── Display ────────────────────────────────────────────────────────
    original = plt.imread(str(img_path))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'YOLOv8n Inference  –  {img_path.name}',
                 fontsize=13, fontweight='bold')

    axes[0].imshow(original)
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(annotated)
    axes[1].set_title(f'Detections  (conf ≥ 0.25)')
    axes[1].axis('off')

    # Print detected objects
    boxes = result.boxes
    if boxes is not None and len(boxes):
        names  = result.names
        labels = [names[int(c)] for c in boxes.cls.tolist()]
        confs  = boxes.conf.tolist()
        print(f'  Detected {len(boxes)} object(s):')
        for lbl, conf in zip(labels, confs):
            print(f'    • {lbl:<20} conf={conf:.2f}')
    else:
        print('  No objects detected above threshold.')

    plt.tight_layout()
    out = run_dir / 'inference_demo.png'
    plt.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.show()
    print(f'[Inference] Saved → {out}')


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    # Step 1 – Train
    run_dir = train_yolo()

    # Step 2 – Show ultralytics results.png (all metrics, all epochs)
    show_results_image(run_dir)

    # Step 3 – Custom convergence analysis + re-plotted curves
    analyze_convergence(run_dir)

    # Step 4 – Inference demo on a random val image
    run_inference(run_dir)


if __name__ == '__main__':
    main()