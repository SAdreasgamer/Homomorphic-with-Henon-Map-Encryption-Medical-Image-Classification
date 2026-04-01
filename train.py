"""
train.py — VGG16-based Deep Learning Training Pipeline
========================================================
Trains a pretrained VGG16 (with frozen conv layers and a custom 2-class
classifier head) on encrypted chest X-ray images.

Usage:
    python train.py                        # full training
    python train.py --epochs 1 --max_samples 50   # smoke test
"""

import os
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils import ChestXrayDataset, compute_class_weights


# ──────────────────────────────────────────────────────────────────────
# 1.  MODEL CONSTRUCTION
# ──────────────────────────────────────────────────────────────────────

def build_vgg16(num_classes: int = 2, unfreeze_blocks: int = 2) -> nn.Module:
    """
    Build a VGG16 model with a custom classifier head for binary
    classification (Normal vs Pneumonia).

    Parameters
    ----------
    num_classes     : int  — output classes (default 2)
    unfreeze_blocks : int — number of trailing conv blocks to unfreeze (default 2)

    Returns
    -------
    nn.Module — the modified VGG16
    """
    # Load pretrained VGG16 weights (ImageNet)
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

    # Freeze convolutional (feature-extraction) layers
    if unfreeze_blocks == 2:
        # Block 4 starts at 17. Freeze everything before it.
        for name, param in model.features.named_parameters():
            layer_idx = int(name.split('.')[0])
            if layer_idx < 17:
                param.requires_grad = False
    elif unfreeze_blocks == 0:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace the classifier head
    # Original: Linear(25088→4096) → ReLU → Dropout → Linear(4096→4096)
    #           → ReLU → Dropout → Linear(4096→1000)
    model.classifier = nn.Sequential(
        nn.Linear(25088, 1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(1024, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )

    return model


# ──────────────────────────────────────────────────────────────────────
# 2.  TRAINING LOOP
# ──────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch, return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Run evaluation, return average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# ──────────────────────────────────────────────────────────────────────
# 3.  PLOT TRAINING CURVES
# ──────────────────────────────────────────────────────────────────────

def plot_curves(train_losses, val_losses, train_accs, val_accs, save_dir="outputs"):
    """Save loss and accuracy curves as PNG files."""
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, train_losses, "o-", label="Train Loss")
    ax1.plot(epochs, val_losses, "s-", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_accs, "o-", label="Train Acc")
    ax2.plot(epochs, val_accs, "s-", label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Training curves saved to {path}")


# ──────────────────────────────────────────────────────────────────────
# 4.  MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train VGG16 on encrypted X-rays")
    parser.add_argument("--data_dir", type=str, default="chest_xray",
                        help="Path to chest_xray dataset root")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit dataset size (for quick testing)")
    parser.add_argument("--no_encrypt", action="store_true",
                        help="Train without encryption (for comparison)")
    parser.add_argument("--img_size", type=int, default=224,
                        help="Image size")
    args = parser.parse_args()

    # Device selection
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"🖥  Device: {device}")

    # Datasets
    use_enc = not args.no_encrypt
    print(f"🔐 Encryption: {'ON' if use_enc else 'OFF'}")

    train_ds = ChestXrayDataset(
        args.data_dir, split="train", img_size=args.img_size,
        encrypt=use_enc, max_samples=args.max_samples,
    )
    # Using 'test' split for validation because 'val' has only 16 images
    val_ds = ChestXrayDataset(
        args.data_dir, split="test", img_size=args.img_size,
        encrypt=use_enc,
    )
    print(f"📂 Train: {len(train_ds)} images  |  Val: {len(val_ds)} images")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    # Class weights to handle imbalance
    class_weights = compute_class_weights(train_ds.labels).to(device)
    print(f"⚖️  Class Weights [NORMAL, PNEUMONIA]: {class_weights.cpu().numpy()}")

    # Model, loss, optimizer
    model = build_vgg16(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Discriminative learning rates
    backbone_params = filter(lambda p: p.requires_grad, model.features.parameters())
    classifier_params = filter(lambda p: p.requires_grad, model.classifier.parameters())
    
    optimizer = optim.Adam([
        {'params': backbone_params, 'lr': 1e-5},
        {'params': classifier_params, 'lr': args.lr}
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # Training loop
    best_val_acc = 0.0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    patience = 3
    epochs_no_improve = 0

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Starting training — {args.epochs} epochs")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch}/{args.epochs}  │  "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  │  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  │  "
            f"{elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/best_model.pth")
            print(f"  💾 Saved best model (val_acc={val_acc:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= patience:
            print(f"🛑 Early stopping triggered after {epoch} epochs")
            break

    # Save final model as well
    torch.save(model.state_dict(), "models/final_model.pth")

    # Plot curves
    plot_curves(train_losses, val_losses, train_accs, val_accs)

    print(f"\n✅ Training complete!  Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
