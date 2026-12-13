"""Member 6 - Sobel edge detection."""
import cv2
import numpy as np

# SAME threshold rule for Sobel, Prewitt and LoG so the comparison is fair:
# a pixel is an edge if its response > THRESH_RATIO * (99th percentile of the response)
THRESH_RATIO = 0.7
SETTINGS = f"Sobel 3x3, edge threshold = {THRESH_RATIO} x 99th percentile of the gradient"


def sobel_edge_detection(gray, ksize=3, ratio=THRESH_RATIO):
    """Returns (gradient magnitude uint8, binary edge map 0/255)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    mag = np.hypot(gx, gy)
    thr = ratio * np.percentile(mag, 99)
    edges = (mag > thr).astype(np.uint8) * 255
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return mag_u8, edges
