"""Member 7 - Prewitt edge detection."""
import cv2
import numpy as np

# SAME threshold rule as Sobel and LoG (see sobel.py)
THRESH_RATIO = 0.7
SETTINGS = f"Prewitt 3x3, edge threshold = {THRESH_RATIO} x 99th percentile of the gradient"

KX = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
KY = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)


def prewitt_edge_detection(gray, ratio=THRESH_RATIO):
    """Returns (gradient magnitude uint8, binary edge map 0/255)."""
    gx = cv2.filter2D(gray, cv2.CV_64F, KX)
    gy = cv2.filter2D(gray, cv2.CV_64F, KY)
    mag = np.hypot(gx, gy)
    thr = ratio * np.percentile(mag, 99)
    edges = (mag > thr).astype(np.uint8) * 255
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return mag_u8, edges
