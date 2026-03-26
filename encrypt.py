"""
encrypt.py — Henon-Map Encryption + Simulated Homomorphic Encryption
=====================================================================
Based on: "Homomorphic with Henon-Map Encryption over Medical Image Data
Confidentiality in Cloud and Classifying Images Using Deep Learning
Approaches in IoT"

Henon Map (chaotic system):
    x(n+1) = y(n) + 1 - a * x(n)^2
    y(n+1) = b * x(n)

Simulated Homomorphic Encryption:
    We use a log-domain transform (np.log1p / np.expm1) to mimic the
    additive-homomorphic property:  E(a) + E(b) = E(a + b).
    In log-domain, multiplication becomes addition, which is the core
    algebraic property that real HE schemes (like Paillier) satisfy.
    This is a *simulation* for practicality and speed.
"""

import numpy as np
from typing import Tuple


# ──────────────────────────────────────────────────────────────────────
# 1.  HENON MAP ENCRYPTION / DECRYPTION
# ──────────────────────────────────────────────────────────────────────

def _generate_henon_sequence(length: int,
                             a: float = 1.4,
                             b: float = 0.3,
                             x0: float = 0.1,
                             y0: float = 0.1) -> np.ndarray:
    """
    Generate a pseudo-random byte sequence using the Henon chaotic map.

    The Henon map produces deterministic but unpredictable values that
    depend sensitively on the initial conditions (x0, y0) and parameters
    (a, b).  We convert the continuous chaotic output to integers in
    [0, 255] so they can be XOR-ed with pixel values.

    Parameters
    ----------
    length : int   — number of bytes to generate (= total pixel count)
    a, b   : float — Henon map parameters (classical: a=1.4, b=0.3)
    x0, y0 : float — initial conditions (act as the *secret key*)

    Returns
    -------
    np.ndarray of uint8, shape (length,)
    """
    x, y = x0, y0
    seq = np.empty(length, dtype=np.float64)

    for i in range(length):
        # Henon map iteration
        x_new = y + 1.0 - a * x * x
        y_new = b * x
        x, y = x_new, y_new

        # Store the chaotic value
        seq[i] = x

    # Normalise to [0, 255] and cast to uint8
    seq = np.abs(seq)
    seq = (seq * 1e10) % 256          # spread across byte range
    return seq.astype(np.uint8)


def henon_map_encrypt(image: np.ndarray,
                      a: float = 1.4,
                      b: float = 0.3,
                      x0: float = 0.1,
                      y0: float = 0.1) -> np.ndarray:
    """
    Encrypt an image using the Henon chaotic map.

    Each pixel is XOR-ed with a corresponding byte from the Henon
    sequence.  Because XOR is its own inverse, the same function can
    decrypt when called with identical parameters.

    Parameters
    ----------
    image : np.ndarray  — input image, uint8, any shape (H, W) or (H, W, C)
    a, b, x0, y0       — Henon map key parameters

    Returns
    -------
    Encrypted image as uint8 ndarray of the same shape.
    """
    flat = image.flatten()
    key_stream = _generate_henon_sequence(len(flat), a, b, x0, y0)
    encrypted_flat = np.bitwise_xor(flat.astype(np.uint8), key_stream)
    return encrypted_flat.reshape(image.shape).astype(np.uint8)


def henon_map_decrypt(image: np.ndarray,
                      a: float = 1.4,
                      b: float = 0.3,
                      x0: float = 0.1,
                      y0: float = 0.1) -> np.ndarray:
    """
    Decrypt a Henon-encrypted image.
    XOR encryption is symmetric — decryption is the same operation.
    """
    return henon_map_encrypt(image, a, b, x0, y0)


# ──────────────────────────────────────────────────────────────────────
# 2.  SIMULATED HOMOMORPHIC ENCRYPTION / DECRYPTION
# ──────────────────────────────────────────────────────────────────────

def pseudo_homomorphic_encrypt(image: np.ndarray) -> np.ndarray:
    """
    Simulate homomorphic encryption using the log1p transform.

    Why this simulates HE:
        Real additively-homomorphic encryption (e.g. Paillier) lets you
        add ciphertexts and get the encryption of the sum of plaintexts:
            E(a) ⊕ E(b) = E(a + b)
        The natural-log transform has an analogous algebraic property:
            log(a * b) = log(a) + log(b)
        So operations in the "encrypted" (log) domain correspond to
        meaningful operations on the original pixel values.

    We use np.log1p (i.e. log(1 + x)) to handle zero-valued pixels.

    Parameters
    ----------
    image : np.ndarray — pixel values (any dtype)

    Returns
    -------
    np.ndarray of float64 — "encrypted" image in log-domain
    """
    return np.log1p(image.astype(np.float64))


def pseudo_homomorphic_decrypt(image: np.ndarray) -> np.ndarray:
    """
    Reverse the simulated homomorphic encryption.

    Applies np.expm1 (exp(x) - 1), the exact inverse of log1p.
    The result is rounded, clipped to [0, 255], and cast to uint8.
    np.round is essential to avoid float truncation errors (e.g.
    254.9999... → 254 without rounding).
    """
    decrypted = np.expm1(image)
    return np.clip(np.round(decrypted), 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────
# 3.  FULL ENCRYPTION / DECRYPTION PIPELINE
# ──────────────────────────────────────────────────────────────────────

def encrypt_pipeline(image: np.ndarray,
                     a: float = 1.4,
                     b: float = 0.3,
                     x0: float = 0.1,
                     y0: float = 0.1) -> np.ndarray:
    """
    Full encryption:  original → Henon map → simulated HE.

    Returns a float64 array (log-domain representation).
    """
    henon_enc = henon_map_encrypt(image, a, b, x0, y0)
    he_enc = pseudo_homomorphic_encrypt(henon_enc)
    return he_enc


def decrypt_pipeline(image: np.ndarray,
                     a: float = 1.4,
                     b: float = 0.3,
                     x0: float = 0.1,
                     y0: float = 0.1) -> np.ndarray:
    """
    Full decryption:  simulated HE inverse → Henon map inverse.

    Returns a uint8 array matching the original image.
    """
    he_dec = pseudo_homomorphic_decrypt(image)
    henon_dec = henon_map_decrypt(he_dec, a, b, x0, y0)
    return henon_dec


# ──────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Round-trip test with a random 64×64 RGB image
    test_img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    enc = encrypt_pipeline(test_img)
    dec = decrypt_pipeline(enc)
    mse = np.mean((test_img.astype(float) - dec.astype(float)) ** 2)
    print(f"Round-trip MSE: {mse:.6f}  (should be 0.0)")
    assert mse == 0.0, "Encryption round-trip failed!"
    print("✅ Encryption module self-test PASSED")
