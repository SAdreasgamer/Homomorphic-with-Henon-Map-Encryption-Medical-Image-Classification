# 🔐 Homomorphic with Henon-Map Encryption — Medical Image Classification

> Based on: *"Homomorphic with Henon-Map Encryption over Medical Image Data Confidentiality in Cloud and Classifying Images Using Deep Learning Approaches in IoT"*

---

## 📁 Project Structure

```
crypto_proj/
├── chest_xray/            # Dataset (train/test/val × NORMAL/PNEUMONIA)
├── models/                # Saved model weights
├── outputs/               # Plots, confusion matrix, curves
│
├── encrypt.py             # Henon-map + simulated homomorphic encryption
├── utils.py               # Data loading, metrics, visualization
├── train.py               # VGG16 training pipeline (PyTorch)
├── evaluate.py            # Evaluation + encryption quality metrics
├── app.py                 # Streamlit demo UI
├── requirements.txt       # Dependencies
└── README.md              # This file
```

---

## 🚀 Run Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Full training (5 epochs)
python train.py

# Quick smoke test (1 epoch, 50 images)
python train.py --epochs 1 --max_samples 50

# Train WITHOUT encryption (for comparison)
python train.py --no_encrypt
```

### 3. Evaluate

```bash
python evaluate.py
```

### 4. Launch Streamlit App

```bash
streamlit run app.py
```

### 5. Test Encryption Module

```bash
python encrypt.py
```

---

## 🧩 How Each Module Works

### `encrypt.py` — Encryption Engine

| Function | Description |
|---|---|
| `henon_map_encrypt()` | Generates a chaotic byte sequence using the Henon map equations (`x' = y + 1 − ax²`, `y' = bx`) and XORs it with pixel values. The parameters `(a, b, x0, y0)` act as the secret key. |
| `pseudo_homomorphic_encrypt()` | Applies `np.log1p()` to simulate additive homomorphic encryption — in log-domain, multiplication becomes addition, mirroring the algebraic property of real HE schemes like Paillier. |
| `encrypt_pipeline()` | Chains Henon → HE. |
| `decrypt_pipeline()` | Chains HE⁻¹ → Henon⁻¹ (exact inverse). |

### `utils.py` — Utilities

- **`ChestXrayDataset`** — PyTorch Dataset that loads images, resizes to 224×224, and optionally applies encryption on-the-fly (no extra disk space needed).
- **`compute_mse()` / `compute_psnr()`** — Quantify encryption quality. Good encryption → high MSE, low PSNR.
- **`plot_encryption_stages()`** — Saves a 4-panel matplotlib figure (Original → Henon → HE → Decrypted).

### `train.py` — Training

- Uses **VGG16** pretrained on ImageNet (via `torchvision.models`).
- **Freezes** all convolutional layers (transfer learning).
- Replaces the classifier head with: `Linear(25088→1024) → ReLU → Dropout → Linear(1024→256) → ReLU → Dropout → Linear(256→2)`.
- Trains with `CrossEntropyLoss` + `Adam` + `StepLR` scheduler.
- Saves best model to `models/best_model.pth`.

### `evaluate.py` — Evaluation

- Loads saved model, runs on encrypted test set.
- Prints **accuracy, precision, recall, F1-score**.
- Saves **confusion matrix** heatmap.
- Computes **MSE / PSNR** on sample images.

### `app.py` — Streamlit UI

- Upload any X-ray → see encrypted versions → get prediction.
- Sidebar controls for Henon map parameters.
- Clean, dark-themed layout.

---

## 📄 How This Maps to the Research Paper

| Paper Section | Implementation |
|---|---|
| Henon chaotic map encryption | `henon_map_encrypt()` — XOR-based pixel scrambling using Henon sequence |
| Homomorphic encryption layer | `pseudo_homomorphic_encrypt()` — log-transform simulation |
| VGG16 deep learning model | `build_vgg16()` — pretrained backbone with custom head |
| IoT/cloud deployment | Streamlit app simulates a cloud-based classification service |
| Performance metrics | MSE, PSNR, accuracy, precision, recall, F1, confusion matrix |

---

## ⚠️ Limitations

1. **Simulated HE** — We use log-transforms instead of real homomorphic encryption (e.g. TenSEAL/Paillier), which would be computationally expensive.
2. **XOR-based Henon encryption** — Real-world image encryption would use more complex permutation + diffusion rounds.
3. **Small validation set** — Only 18 images in the val split; metrics may be noisy.
4. **Encryption slows data loading** — The Henon sequence is generated in a Python loop; a Cython/Numba version would be ~100× faster.

---

## 🔮 Future Improvements

- Replace simulated HE with **TenSEAL** (CKKS scheme) for real encrypted inference.
- Use **Numba** or **Cython** to accelerate Henon sequence generation.
- Add **Arnold cat map** or **DNA encoding** as alternative encryption methods.
- Train on **larger datasets** (CheXpert, MIMIC-CXR) with more classes.
- Deploy as a **Flask/FastAPI** REST API with Docker.

---

## 🎤 Viva Questions & Answers

**Q1: What is the Henon map and why is it used for encryption?**
> The Henon map is a 2D discrete chaotic system defined by `x' = y + 1 − ax²`, `y' = bx`. It produces deterministic but highly unpredictable sequences that are sensitive to initial conditions — small changes in `(x0, y0)` produce completely different outputs. This makes it suitable for generating encryption key streams.

**Q2: How does homomorphic encryption work and how did you simulate it?**
> Real HE allows computations on ciphertexts that correspond to operations on plaintexts (e.g., Paillier: `E(a) × E(b) = E(a + b)`). We simulate this using log-transforms: `log(a × b) = log(a) + log(b)`, which has the same algebraic structure. This lets us demonstrate the concept without the ~1000× computational overhead of real HE.

**Q3: Why did you use VGG16 specifically?**
> The paper specifies VGG16. It's a deep but straightforward CNN architecture that works well with transfer learning. Its 16 layers provide excellent feature extraction from ImageNet pretraining, and the classifier head is easily replaceable for custom tasks.

**Q4: What is transfer learning and how is it used here?**
> Transfer learning reuses a model trained on a large dataset (ImageNet, 1.2M images) for a smaller target task. We freeze VGG16's convolutional layers (pretrained features) and only train the final classifier layers. This reduces training time dramatically and prevents overfitting on our relatively small dataset.

**Q5: How do you ensure the encryption is reversible?**
> Henon encryption uses XOR, which is its own inverse (`a ⊕ b ⊕ b = a`). The same key stream used to encrypt can decrypt. The log-transform uses `np.log1p` / `np.expm1`, which are exact mathematical inverses. The round-trip test in `encrypt.py` verifies MSE = 0.

**Q6: What do MSE and PSNR tell you about encryption quality?**
> MSE (Mean Squared Error) measures average pixel-level difference. PSNR (Peak Signal-to-Noise Ratio) expresses this in dB. For good encryption: MSE should be HIGH (pixels are drastically changed) and PSNR should be LOW (encrypted image looks nothing like the original).

**Q7: Can the model classify encrypted images as accurately as unencrypted ones?**
> With sufficient training on encrypted data, yes — the model learns features from the encrypted representation. However, accuracy may be slightly lower because encryption distorts spatial relationships that CNNs exploit. The paper argues this trade-off is acceptable for privacy-sensitive medical data.

**Q8: What are the security limitations of your implementation?**
> The XOR-based Henon encryption is vulnerable to known-plaintext attacks. The log-transform is not cryptographically secure — it's deterministic and easily reversible. A production system would use AES for confidentiality and TenSEAL/SEAL for homomorphic computation.

---

## 💡 Tips for Presentation / Demo

1. **Start with the Streamlit app** — Upload an X-ray, show the encryption pipeline visually, then show the classification result. This is the most impressive demo.
2. **Show the encryption stages side-by-side** — Use the `outputs/encryption_stages.png` plot.
3. **Compare encrypted vs unencrypted accuracy** — Train with `--no_encrypt` and show both results.
4. **Show the confusion matrix** — Demonstrates the model's strengths and weaknesses.
5. **Explain the security–performance trade-off** — The paper's core contribution is showing that you can classify encrypted data without decrypting it first.
6. **Have fallback slides** — In case training takes too long during demo, have pre-generated outputs ready.
# Homomorphic-with-Henon-Map-Encryption-Medical-Image-Classification
