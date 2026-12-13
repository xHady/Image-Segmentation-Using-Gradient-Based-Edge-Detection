"""Member 8 - Laplacian of Gaussian: Gaussian blur, then Laplacian, then zero-crossings."""
import cv2
import numpy as np

# SAME threshold rule as Sobel and Prewitt (see sobel.py)
THRESH_RATIO = 0.7
SIGMA = 1.4
KSIZE = 2 * int(np.ceil(3 * SIGMA)) + 1          # = 11, covers 3 sigma on each side
SETTINGS = (f"LoG: Gaussian {KSIZE}x{KSIZE} sigma={SIGMA}, then Laplacian 3x3, zero-crossing "
            f"with slope > {THRESH_RATIO} x 99th percentile")


def log_edge_detection(gray, ksize=KSIZE, sigma=SIGMA, ratio=THRESH_RATIO):
    """Returns (|LoG| response uint8, binary edge map 0/255).

    An edge = a sign change (zero-crossing) of the LoG response between two
    neighbouring pixels, where the jump is strong enough to ignore weak noise.
    """
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    lap = cv2.Laplacian(blurred, cv2.CV_64F, ksize=3)
    thr = ratio * np.percentile(np.abs(lap), 99)

    edges = np.zeros(gray.shape, dtype=bool)
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:      # right, down, 2 diagonals
        nb = np.roll(lap, (-dy, -dx), axis=(0, 1))
        edges |= (lap * nb < 0) & (np.abs(lap - nb) > thr)
    edges[0, :] = edges[-1, :] = False                    # remove wrap-around artifacts
    edges[:, 0] = edges[:, -1] = False

    mag_u8 = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return mag_u8, edges.astype(np.uint8) * 255
