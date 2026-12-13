"""Member 2 - Gaussian noise with 3 fixed levels (fixed seed so results are repeatable)."""
import numpy as np

# Levels from the project plan (pixel range 0-255): Low = 10, Medium = 20, High = 30
NOISE_SIGMAS = {"low": 10, "medium": 20, "high": 30}


def add_gaussian_noise(gray, sigma, mean=0, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, sigma, gray.shape)
    return np.clip(gray.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def make_all_noisy(gray):
    """Returns {"low": img, "medium": img, "high": img}."""
    return {name: add_gaussian_noise(gray, s) for name, s in NOISE_SIGMAS.items()}
