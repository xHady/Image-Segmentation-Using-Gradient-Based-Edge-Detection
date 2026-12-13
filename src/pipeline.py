"""Member 9 - Full pipeline: gray -> noise -> filters -> hist eq -> edge detection."""
import csv
from pathlib import Path

import cv2
import numpy as np

from src.image_io import load_image, resize_max, to_gray, save_image
from src.noise import make_all_noisy, NOISE_SIGMAS
from src.mean_filter import mean_filter, SETTINGS as MEAN_SETTINGS
from src.median_filter import median_filter, SETTINGS as MEDIAN_SETTINGS
from src.histogram import histogram_equalization, plot_histograms
from src.sobel import sobel_edge_detection, SETTINGS as SOBEL_SETTINGS
from src.prewitt import prewitt_edge_detection, SETTINGS as PREWITT_SETTINGS
from src.log_edge import log_edge_detection, SETTINGS as LOG_SETTINGS

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
DEFAULT_IMAGE = BASE_DIR / "images" / "input" / "Apple.png"
MAX_SIDE = 512                               # big images are shrunk to this size (speed)
LEVELS = list(NOISE_SIGMAS.keys())           # low, medium, high

DETECTORS = {
    "Sobel": sobel_edge_detection,
    "Prewitt": prewitt_edge_detection,
    "LoG": log_edge_detection,
}


def edge_match(edges, reference):
    """How close an edge map is to the clean-image edge map (F1 score in %, 1 pixel tolerance)."""
    k = np.ones((3, 3), np.uint8)
    e, r = edges > 0, reference > 0
    near_r = cv2.dilate(r.astype(np.uint8), k) > 0
    near_e = cv2.dilate(e.astype(np.uint8), k) > 0
    precision = (e & near_r).sum() / max(e.sum(), 1)
    recall = (r & near_e).sum() / max(r.sum(), 1)
    return 200.0 * precision * recall / max(precision + recall, 1e-9)


def run_pipeline(image_path=DEFAULT_IMAGE, results_dir=RESULTS_DIR, save=True, log=print):
    """Run every stage. Returns a dict with all images (in memory) and edge stats.

    res["original"], res["gray"]
    res["noisy"|"mean"|"median"][level]
    res["sources"]               -> the 10 images (Gray + 3 levels x noisy/mean/median)
    res["hist"][source]          -> (before, equalized)
    res["inputs"][name]          -> every image that goes to edge detection
                                    (the 10 sources + their "_eq" equalized versions)
    res["edges"][name][detector] -> (magnitude, binary_edges)
    res["stats"]                 -> list of (name, detector, edge_percent, match_with_clean_percent)
    """
    results_dir = Path(results_dir)
    stem = Path(image_path).stem
    res = {"stem": stem, "noisy": {}, "mean": {}, "median": {},
           "hist": {}, "inputs": {}, "edges": {}, "stats": []}

    def out(name, img):
        if save:
            save_image(results_dir / name, img)

    # 1) Load + grayscale
    log("[1/5] Loading image and converting to grayscale")
    res["original"] = resize_max(load_image(image_path), MAX_SIDE)
    res["gray"] = to_gray(res["original"])
    out(f"{stem}.png", res["original"])
    out(f"{stem}_Gray.png", res["gray"])

    # 2) Noise
    log("[2/5] Adding Gaussian noise (low / medium / high)")
    res["noisy"] = make_all_noisy(res["gray"])
    for lvl, img in res["noisy"].items():
        out(f"Noise_{lvl}.png", img)

    # 3) Noise removal
    log("[3/5] Applying Mean and Median filters")
    for lvl in LEVELS:
        res["mean"][lvl] = mean_filter(res["noisy"][lvl])
        res["median"][lvl] = median_filter(res["noisy"][lvl])
        out(f"Mean_{lvl}.png", res["mean"][lvl])
        out(f"Median_{lvl}.png", res["median"][lvl])

    sources = {"Gray": res["gray"]}
    for lvl in LEVELS:
        sources[f"Noise_{lvl}"] = res["noisy"][lvl]
        sources[f"Mean_{lvl}"] = res["mean"][lvl]
        sources[f"Median_{lvl}"] = res["median"][lvl]
    res["sources"] = list(sources.keys())

    # 4) Histogram equalization (on the gray image and the filtered / noisy images)
    log("[4/5] Histogram equalization")
    for name, img in sources.items():
        eq = histogram_equalization(img)
        res["hist"][name] = (img, eq)
        out(f"Histogram_Results/{name}_equalized.png", eq)
        if save:
            fig = plot_histograms(img, eq, title=name)
            fig.savefig(results_dir / "Histogram_Results" / f"{name}_hist_compare.png", dpi=80)

    # Edge detection runs on the 10 sources AND on their equalized versions
    for name, (img, eq) in res["hist"].items():
        res["inputs"][name] = img
        res["inputs"][name + "_eq"] = eq

    # 5) Edge detection
    log("[5/5] Edge detection: Sobel, Prewitt, LoG")
    for name, img in res["inputs"].items():
        res["edges"][name] = {d: fn(img) for d, fn in DETECTORS.items()}
        for det, (mag, edges) in res["edges"][name].items():
            out(f"Edges/{det}_{name}_mag.png", mag)
            out(f"Edges/{det}_{name}_edges.png", edges)
    for name in res["inputs"]:
        clean = "Gray_eq" if name.endswith("_eq") else "Gray"      # compare like with like
        for det in DETECTORS:
            edges = res["edges"][name][det][1]
            res["stats"].append((name, det,
                                 round(100.0 * (edges > 0).mean(), 3),
                                 round(edge_match(edges, res["edges"][clean][det][1]), 1)))

    if save:
        (results_dir / "filter_settings.txt").write_text(
            "\n".join([MEAN_SETTINGS, MEDIAN_SETTINGS, SOBEL_SETTINGS, PREWITT_SETTINGS,
                       LOG_SETTINGS, f"Noise sigmas: {NOISE_SIGMAS}",
                       f"Image resized so the longest side is {MAX_SIDE}px"]) + "\n",
            encoding="utf-8")
        with open(results_dir / "edge_stats.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source", "detector", "edge_pixels_percent", "match_with_clean_percent"])
            w.writerows(res["stats"])
    log("Done.")
    return res
