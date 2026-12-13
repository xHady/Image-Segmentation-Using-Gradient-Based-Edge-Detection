"""Member 4 - Median filter."""
import cv2

KERNEL = 3
SETTINGS = f"Median filter, kernel {KERNEL}x{KERNEL} (cv2.medianBlur)"


def median_filter(img, k=KERNEL):
    return cv2.medianBlur(img, k)
