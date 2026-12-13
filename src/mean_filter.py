"""Member 3 - Mean filter (manual implementation, reflect padding)."""
import numpy as np

KERNEL = 3
SETTINGS = f"Mean filter, kernel {KERNEL}x{KERNEL}, border: reflect"


def mean_filter(img, k=KERNEL):
    pad = k // 2
    padded = np.pad(img, pad, mode="reflect").astype(np.float64)
    h, w = img.shape
    total = np.zeros((h, w), dtype=np.float64)
    for i in range(k):              # add the k*k shifted copies, then divide
        for j in range(k):
            total += padded[i:i + h, j:j + w]
    return np.round(total / (k * k)).astype(np.uint8)
