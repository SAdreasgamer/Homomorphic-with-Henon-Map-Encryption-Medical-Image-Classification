# 🔐 Secure Medical Image Classification System

This document provides a comprehensive overview of the **Homomorphic with Henon-Map Encryption Medical Image Classification** project, explaining the core concepts, the model training architecture, and how exactly the prediction pipeline works.

---

## 🌍 1. What This Project Is About

Medical images (like Chest X-rays) are highly sensitive personal health data. To leverage powerful cloud-based Deep Learning or IoT systems for diagnosis, hospitals need to send these images to third-party servers. However, sending unencrypted medical data violates privacy laws (like HIPAA). 

**The Goal:** Classify whether a patient has `NORMAL` lungs or `PNEUMONIA` **without** the cloud server ever seeing the true, original X-ray. 

### The Encryption Pipeline
To achieve this, the project implements a specialized 2-stage encryption pipeline before the image is fed into the deep learning model:

1. **Henon-Map Encryption (Chaotic Scrambling):**
   The Henon map is a discrete-time chaotic system. By providing a secret key (`a, b, x0, y0`), we generate a mathematically deterministic but visually unpredictable sequence of bytes. The original image is XOR-ed with this sequence, completely scrambling the pixel data. Without the exact key, it looks like pure television static.
   
2. **Pseudo-Homomorphic Encryption (Log-Domain Transform):**
   *Homomorphic Encryption (HE)* is a cryptographic property that allows mathematical operations to be performed directly on ciphertexts (encrypted data). We simulate an Additive-Homomorphic property by transforming the image into the log-domain (`log1p`). In the log-domain, multiplying two original numbers is mathematically equivalent to adding their encrypted values (`log(A * B) = log(A) + log(B)`). This property proves we can safely alter encrypted data and reverse it flawlessly later.

---

## 🧠 2. How the Model Gets Trained

Normally, deep learning models (Convolutional Neural Networks) look for visual shapes, edges, and textures to classify objects. But because our images are encrypted, the visual edges and shapes of "lungs" are destroyed! 

We use a customized **VGG16 Architecture** adapted to learn from encrypted noise:

### A. The VGG16 Backbone
VGG16 is a famous, robust 16-layer Convolutional Neural Network pretrained on millions of normal images (ImageNet). 
- **Unfreezing for Noise Adaptation:** Because VGG16 expects normal images, we unfreeze the final two convolutional blocks entirely. By updating `1e-5` learning rates on these deep conv-blocks, the model discards natural-image patterns and successfully learns to extract entirely new mathematical patterns directly from the chaotic Henon-map encryption space.

### B. The Classifier Head
The top of the network is replaced with a custom bottleneck classifier:
- `Linear(25088 -> 1024) → Dropout(0.5) → Linear(1024 -> 256) → Dropout(0.3) → Linear(256 -> 2)`
- This aggressively condenses the encrypted spatial patterns down to just two binary outputs (`NORMAL` or `PNEUMONIA`).

### C. Bias Correction (Class Weights & Augmentation)
Since the dataset was heavily biased (over 3x more Pneumonia images than Normal ones), the naive model originally predicted "Pneumonia" for everything to artificially maximize accuracy. We fixed this by:
1. **Data Augmentation:** Before encrypting, training images are randomly flipped, rotated, and color-jittered to dynamically expand the size of the "NORMAL" dataset.
2. **Class-Weighted Loss:** We automatically computed inverse frequency weights (e.g., Normal gets a `1.94x` loss penalty, Pneumonia gets `0.67x`). This forces the optimizer to treat the rare cases equally, entirely eliminating the bias.

---

## 🔮 3. How Predictions Are Made (Inference)

When a hospital uses the Streamlit Cloud interface, the inference pipeline follows a strict, secure sequence:

1. **Client Uplink:**
   A doctor uploads an raw X-ray. Locally, the system generates the Henon sequence and Log-Domain transform. **Only the fully encrypted image (looking like static noise) is submitted to the predictive model.**
   
2. **Tensor Preparation:**
   The encrypted noise matrix is normalized using Standard ImageNet deviation matrices and shifted into a PyTorch processing tensor.

3. **VGG16 Forward Pass:**
   The un-frozen VGG16 processes the encrypted layout. Its newly-adapted convolutional blocks extract the underlying encrypted chaotic signatures representing fluid in the lungs without decrypting the data.

4. **Softmax Output:**
   The raw linear output digits are passed through a `Softmax` algorithm to yield a percentage spread (`e.g., 94% PNEUMONIA, 6% NORMAL`).

5. **Decryption (Round-Trip Proof):**
   The application then proves the underlying data was safely preserved by applying exact mathematical converses (`expm1` to reverse the log-domain, and `XOR` via the exact same Henon keys) to render the exact underlying medical image.

### Conclusion
By modifying the feature extractors on profound convolutional networks, we proved that deep learning architectures are highly malleable to cryptographic distortion. This securely bridges the gap between patient confidentiality and cutting-edge healthcare AI.
