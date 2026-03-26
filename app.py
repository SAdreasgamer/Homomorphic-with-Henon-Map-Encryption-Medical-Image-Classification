"""
app.py — Streamlit Demo Application
=====================================
Provides a simple, clean web UI to demonstrate the encryption +
classification pipeline:
  1. Upload a chest X-ray image
  2. View encryption stages (original → Henon → HE → decrypted)
  3. See VGG16 prediction with confidence score

Usage:
    streamlit run app.py
"""

import os
import numpy as np
from PIL import Image
import torch
import streamlit as st

from encrypt import (
    henon_map_encrypt,
    pseudo_homomorphic_encrypt,
    encrypt_pipeline,
    decrypt_pipeline,
)
from utils import ChestXrayDataset, CLASS_NAMES
from train import build_vgg16
from torchvision import transforms


# ──────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────

MODEL_PATH = "models/best_model.pth"
IMG_SIZE = 224
HENON_PARAMS = {"a": 1.4, "b": 0.3, "x0": 0.1, "y0": 0.1}

# ImageNet normalisation stats (same as training)
NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


# ──────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    """Load the trained VGG16 model (cached so it loads only once)."""
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    model = build_vgg16(num_classes=2).to(device)

    if os.path.exists(MODEL_PATH):
        state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
    else:
        st.warning(f"⚠️ Model file not found at `{MODEL_PATH}`. Train the model first.")

    return model, device


def preprocess_for_inference(encrypted_img: np.ndarray) -> torch.Tensor:
    """
    Convert an encrypted (log-domain float64) image to a normalised
    tensor ready for VGG16 inference.
    """
    # Scale to [0, 1]
    img = encrypted_img / np.log1p(255.0)
    tensor = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)
    tensor = NORMALIZE(tensor)
    return tensor.unsqueeze(0)  # add batch dimension


# ──────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ──────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Medical Image Encryption & Classification",
        page_icon="🔐",
        layout="wide",
    )

    # ── Header ──
    st.title("🔐 Medical Image Encryption & Classification")
    st.markdown(
        "Upload a chest X-ray to see **Henon-map encryption**, "
        "**simulated homomorphic encryption**, and **VGG16 classification** in action."
    )
    st.divider()

    # ── Sidebar ──
    with st.sidebar:
        st.header("⚙️ Henon Map Parameters")
        a = st.slider("a", 1.0, 2.0, 1.4, 0.01)
        b = st.slider("b", 0.1, 0.5, 0.3, 0.01)
        x0 = st.slider("x₀ (initial condition)", 0.01, 1.0, 0.1, 0.01)
        y0 = st.slider("y₀ (initial condition)", 0.01, 1.0, 0.1, 0.01)
        henon_params = {"a": a, "b": b, "x0": x0, "y0": y0}

    # ── File Upload ──
    uploaded = st.file_uploader(
        "Upload a Chest X-ray (JPEG / PNG)", type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        # Load and resize
        img_pil = Image.open(uploaded).convert("RGB")
        img_pil = img_pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        img_np = np.array(img_pil, dtype=np.uint8)

        # ── Encryption Stages ──
        st.subheader("🔐 Encryption Pipeline")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.image(img_np, caption="Original", use_container_width=True)

        henon_enc = henon_map_encrypt(img_np, **henon_params)
        with col2:
            st.image(henon_enc, caption="Henon Encrypted", use_container_width=True)

        full_enc = pseudo_homomorphic_encrypt(henon_enc)
        # Normalise for display
        display_enc = (full_enc - full_enc.min()) / (full_enc.max() - full_enc.min() + 1e-8)
        with col3:
            st.image(display_enc, caption="Homomorphic Encrypted", use_container_width=True)

        decrypted = decrypt_pipeline(
            encrypt_pipeline(img_np, **henon_params), **henon_params
        )
        with col4:
            st.image(decrypted, caption="Decrypted", use_container_width=True)

        st.divider()

        # ── Classification ──
        st.subheader("🧠 VGG16 Classification")

        model, device = load_model()

        # Prepare encrypted image for inference
        encrypted_full = encrypt_pipeline(img_np, **henon_params)
        input_tensor = preprocess_for_inference(encrypted_full).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            pred_label = CLASS_NAMES[pred_idx]
            confidence = probs[pred_idx] * 100

        # Display result
        if pred_label == "PNEUMONIA":
            st.error(f"🫁 **Prediction: {pred_label}**  —  Confidence: {confidence:.1f}%")
        else:
            st.success(f"✅ **Prediction: {pred_label}**  —  Confidence: {confidence:.1f}%")

        # Probability bar chart
        st.bar_chart(
            data={"Class": CLASS_NAMES, "Probability": probs.tolist()},
            x="Class",
            y="Probability",
        )

    else:
        st.info("👆 Upload a chest X-ray image to get started.")


if __name__ == "__main__":
    main()
