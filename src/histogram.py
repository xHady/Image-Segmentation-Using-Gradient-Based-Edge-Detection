"""Member 5 - Histogram equalization + before/after figure."""
import cv2
from matplotlib.figure import Figure


def histogram_equalization(img):
    return cv2.equalizeHist(img)


def plot_histograms(before, after, fig=None, title=""):
    """Images + histograms before/after on a matplotlib Figure (no plt.show)."""
    fig = fig or Figure(figsize=(9, 6))
    fig.clear()
    ax = fig.subplots(2, 2)
    ax[0, 0].imshow(before, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("Before")
    ax[0, 1].imshow(after, cmap="gray", vmin=0, vmax=255)
    ax[0, 1].set_title("After")
    ax[0, 0].axis("off")
    ax[0, 1].axis("off")
    ax[1, 0].hist(before.ravel(), bins=256, range=(0, 256), color="tab:blue", histtype="stepfilled")
    ax[1, 0].set_title("Histogram Before")
    ax[1, 1].hist(after.ravel(), bins=256, range=(0, 256), color="tab:orange", histtype="stepfilled")
    ax[1, 1].set_title("Histogram After")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
