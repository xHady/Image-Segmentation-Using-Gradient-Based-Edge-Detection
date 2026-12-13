"""Member 1 - Read / save images, convert to grayscale (works with Unicode paths on Windows)."""
import os
import cv2
import numpy as np


def load_image(path):
    """Read a BGR color image. Raises FileNotFoundError if it cannot be read."""
    path = str(path)
    img = None
    if os.path.isfile(path):
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def resize_max(img, max_side=512):
    """Shrink the image so its longest side is max_side (keeps the aspect ratio).
    Small images are not changed. This keeps the whole project fast."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def to_gray(img):
    if img.ndim == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def save_image(path, img):
    """Save an image (creates the folder if needed). Raises an error if saving fails."""
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    buf.tofile(path)
