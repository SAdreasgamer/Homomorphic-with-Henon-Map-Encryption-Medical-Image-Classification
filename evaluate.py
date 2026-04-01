"""
evaluate.py — Model Evaluation & Encryption Quality Metrics
=============================================================
Loads the trained VGG16 model, runs inference on the encrypted test set,
and produces:
  • Classification report (accuracy, precision, recall, F1)
  • Confusion matrix plot
  • Encryption quality metrics (MSE, PSNR) on sample images

Usage:
    python evaluate.py
    python evaluate.py --model_path models/best_model.pth
"""

import os
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from train import build_vgg16
from utils import (
    ChestXrayDataset,
    load_image_paths,
    compute_mse,
    compute_psnr,
    plot_encryption_stages,
    CLASS_NAMES,
)
from encrypt import henon_map_encrypt, encrypt_pipeline


# ──────────────────────────────────────────────────────────────────────
# 1.  RUN INFERENCE
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_all(model, loader, device):
    """Run inference on a DataLoader, return true labels and predictions."""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels)

    return np.array(all_labels), np.array(all_preds)


# ──────────────────────────────────────────────────────────────────────
# 2.  CONFUSION MATRIX PLOT
# ──────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, save_path="outputs/confusion_matrix.png"):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Confusion matrix saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# 3.  ENCRYPTION QUALITY EVALUATION
# ──────────────────────────────────────────────────────────────────────

def evaluate_encryption_quality(data_dir: str, num_samples: int = 5):
    """
    Pick random test images, compute MSE and PSNR between original and
    Henon-encrypted versions, and print results.
    """
    paths, labels = load_image_paths(data_dir, "test")
    indices = np.random.choice(len(paths), size=min(num_samples, len(paths)), replace=False)

    print(f"\n{'='*60}")
    print("  Encryption Quality Metrics (original vs Henon-encrypted)")
    print(f"{'='*60}")
    print(f"{'Image':<40} {'MSE':>10} {'PSNR (dB)':>12}")
    print("-" * 64)

    mse_vals, psnr_vals = [], []
    for idx in indices:
        img = np.array(Image.open(paths[idx]).convert("RGB").resize((224, 224)))
        enc = henon_map_encrypt(img)

        mse = compute_mse(img, enc)
        psnr = compute_psnr(img, enc)
        mse_vals.append(mse)
        psnr_vals.append(psnr)

        fname = os.path.basename(paths[idx])
        print(f"{fname:<40} {mse:>10.2f} {psnr:>12.2f}")

    print("-" * 64)
    print(f"{'Average':<40} {np.mean(mse_vals):>10.2f} {np.mean(psnr_vals):>12.2f}")

    # Also save a sample encryption visualisation
    sample = np.array(Image.open(paths[indices[0]]).convert("RGB").resize((224, 224)))
    plot_encryption_stages(sample, save_path="outputs/encryption_stages.png")


# ──────────────────────────────────────────────────────────────────────
# 4.  MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate trained VGG16")
    parser.add_argument("--data_dir", type=str, default="chest_xray")
    parser.add_argument("--model_path", type=str, default="models/best_model.pth")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"🖥  Device: {device}")

    # Load model
    model = build_vgg16(num_classes=2).to(device)
    state = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    print(f"📦 Loaded model from {args.model_path}")

    # Build test dataset (encrypted)
    test_ds = ChestXrayDataset(
        args.data_dir, split="test", img_size=args.img_size, encrypt=True
    )
    print(f"📂 Test set: {len(test_ds)} images")

    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    # Run inference
    y_true, y_pred = predict_all(model, test_loader, device)

    # Classification report
    print(f"\n{'='*60}")
    print("  Classification Report")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print(f"Overall Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    
    unique, counts = np.unique(y_pred, return_counts=True)
    pred_counts = dict(zip(unique, counts))
    print(f"\nPrediction Counts:")
    for idx, count in pred_counts.items():
        print(f"  - {CLASS_NAMES[idx]}: {count}")

    # Confusion matrix
    os.makedirs("outputs", exist_ok=True)
    plot_confusion_matrix(y_true, y_pred)

    # Encryption quality
    evaluate_encryption_quality(args.data_dir)

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
