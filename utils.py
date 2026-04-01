"""
utils.py — Dataset Loading, Preprocessing, Metrics & Visualization
====================================================================
Provides helper functions used across the project:
  • Data loading for the chest-xray dataset
  • PyTorch Dataset wrapper with on-the-fly encryption
  • Encryption-quality metrics (MSE, PSNR)
  • Matplotlib visualisation of encryption stages
"""

import os
import numpy as np
from PIL import Image
from typing import Tuple, Optional, List

import torch
from torch.utils.data import Dataset
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt

from encrypt import (
    henon_map_encrypt,
    pseudo_homomorphic_encrypt,
    encrypt_pipeline,
    decrypt_pipeline,
)

# ──────────────────────────────────────────────────────────────────────
# 1.  DATASET LOADING
# ──────────────────────────────────────────────────────────────────────

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def load_image_paths(root_dir: str, split: str = "train") -> Tuple[List[str], List[int]]:
    """
    Walk `root_dir/<split>/{NORMAL,PNEUMONIA}` and return lists of
    (file_path, label) pairs.

    Parameters
    ----------
    root_dir : str   — path to the chest_xray folder
    split    : str   — one of "train", "test", "val"

    Returns
    -------
    paths  : list[str]
    labels : list[int]   (0 = NORMAL, 1 = PNEUMONIA)
    """
    base = os.path.join(root_dir, split)
    paths, labels = [], []
    for cls_name in CLASS_NAMES:
        cls_dir = os.path.join(base, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            fpath = os.path.join(cls_dir, fname)
            if os.path.isfile(fpath) and not fname.startswith("."):
                paths.append(fpath)
                labels.append(CLASS_TO_IDX[cls_name])
    return paths, labels

def compute_class_weights(labels: List[int], num_classes: int = 2) -> torch.Tensor:
    """Compute balanced class weights for CrossEntropyLoss."""
    class_counts = np.bincount(labels, minlength=num_classes)
    class_counts = np.maximum(class_counts, 1) # Avoid division by zero
    total = len(labels)
    # Weight = total / (num_classes * class_count)
    weights = total / (num_classes * class_counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


# ──────────────────────────────────────────────────────────────────────
# 2.  PYTORCH DATASET WITH ON-THE-FLY ENCRYPTION
# ──────────────────────────────────────────────────────────────────────

class ChestXrayDataset(Dataset):
    """
    PyTorch dataset that:
      1. Loads an X-ray image from disk
      2. Resizes to (img_size × img_size)
      3. Optionally applies the full encryption pipeline
      4. Returns a normalised float32 tensor + integer label

    On-the-fly encryption keeps disk usage low — we never need to store
    a second copy of the entire dataset.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        img_size: int = 224,
        encrypt: bool = True,
        max_samples: Optional[int] = None,
        henon_params: dict = None,
    ):
        self.img_size = img_size
        self.encrypt = encrypt
        self.henon_params = henon_params or {"a": 1.4, "b": 0.3, "x0": 0.1, "y0": 0.1}

        self.paths, self.labels = load_image_paths(root_dir, split)
        self.split = split
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        ])

        # Optional: limit dataset size for fast experimentation
        if max_samples is not None:
            self.paths = self.paths[:max_samples]
            self.labels = self.labels[:max_samples]

        # Standard ImageNet normalisation (VGG16 was pretrained on these stats)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Load and resize
        img = Image.open(self.paths[idx]).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        
        if self.split == 'train':
            img = self.augment(img)

        img_np = np.array(img, dtype=np.uint8)  # (H, W, 3)

        if self.encrypt:
            # Apply full encryption pipeline → returns float64 log-domain
            img_np = encrypt_pipeline(img_np, **self.henon_params)
            # Scale log-domain values to [0, 1]
            img_np = img_np / (np.log1p(255.0))  # max possible log1p value

        else:
            img_np = img_np.astype(np.float32) / 255.0

        # Convert to tensor (C, H, W)
        tensor = torch.from_numpy(img_np.astype(np.float32)).permute(2, 0, 1)
        tensor = self.normalize(tensor)

        return tensor, self.labels[idx]


# ──────────────────────────────────────────────────────────────────────
# 3.  ENCRYPTION QUALITY METRICS
# ──────────────────────────────────────────────────────────────────────

def compute_mse(original: np.ndarray, encrypted: np.ndarray) -> float:
    """Mean Squared Error between original and encrypted images."""
    return float(np.mean((original.astype(np.float64) - encrypted.astype(np.float64)) ** 2))


def compute_psnr(original: np.ndarray, encrypted: np.ndarray, max_val: float = 255.0) -> float:
    """
    Peak Signal-to-Noise Ratio (dB).
    Higher PSNR → images are more similar.
    For good encryption, PSNR should be LOW.
    """
    mse = compute_mse(original, encrypted)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / mse))


# ──────────────────────────────────────────────────────────────────────
# 4.  VISUALISATION
# ──────────────────────────────────────────────────────────────────────

def plot_encryption_stages(
    image: np.ndarray,
    save_path: Optional[str] = None,
    henon_params: dict = None,
) -> None:
    """
    Show four stages side-by-side:
        Original → Henon Encrypted → Homomorphic Encrypted → Decrypted

    Parameters
    ----------
    image      : np.ndarray uint8 (H, W, 3)
    save_path  : if provided, saves the figure to this path
    henon_params : dict with keys a, b, x0, y0
    """
    params = henon_params or {"a": 1.4, "b": 0.3, "x0": 0.1, "y0": 0.1}

    henon_enc = henon_map_encrypt(image, **params)
    full_enc = pseudo_homomorphic_encrypt(henon_enc)
    decrypted = decrypt_pipeline(encrypt_pipeline(image, **params), **params)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    titles = ["Original", "Henon Encrypted", "Homomorphic Encrypted", "Decrypted"]
    images = [image, henon_enc, full_enc, decrypted]

    for ax, title, img in zip(axes, titles, images):
        if img.dtype == np.float64:
            # Normalise log-domain for display
            disp = (img - img.min()) / (img.max() - img.min() + 1e-8)
        else:
            disp = img
        ax.imshow(disp)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test dataset loading
    paths, labels = load_image_paths("chest_xray", "train")
    print(f"Train: {len(paths)} images  |  "
          f"NORMAL={labels.count(0)}  PNEUMONIA={labels.count(1)}")

    # Test metrics on a synthetic image
    img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    enc = henon_map_encrypt(img)
    print(f"MSE (orig vs enc):  {compute_mse(img, enc):.2f}")
    print(f"PSNR (orig vs enc): {compute_psnr(img, enc):.2f} dB")

    # Generate visualisation
    if len(paths) > 0:
        sample = np.array(Image.open(paths[0]).convert("RGB").resize((224, 224)))
        plot_encryption_stages(sample, save_path="outputs/encryption_stages.png")
        print("✅ Visualisation saved to outputs/encryption_stages.png")

    print("✅ Utils module self-test PASSED")
