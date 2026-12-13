"""Member 10 - Simple tests. Run from the project folder:  python tests/test_pipeline.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import pipeline, sobel, prewitt, log_edge
from src.image_io import load_image, to_gray
from src.noise import NOISE_SIGMAS, add_gaussian_noise
from src.mean_filter import mean_filter
from src.median_filter import median_filter
from src.histogram import histogram_equalization


def synthetic_image():
    """Black square on white background: easy image with known edges."""
    img = np.full((64, 64), 255, np.uint8)
    img[16:48, 16:48] = 0
    return img


def test_image_input():
    img = load_image(pipeline.DEFAULT_IMAGE)
    assert img.ndim == 3 and img.dtype == np.uint8
    assert to_gray(img).ndim == 2
    try:
        load_image("no_such_file.png")
        assert False, "should raise"
    except FileNotFoundError:
        pass


def test_noise_levels_match_plan():
    assert NOISE_SIGMAS == {"low": 10, "medium": 20, "high": 30}
    g = synthetic_image()
    assert np.array_equal(add_gaussian_noise(g, 20), add_gaussian_noise(g, 20))   # repeatable
    assert add_gaussian_noise(g, 30).std() != g.std()


def test_filters_reduce_noise():
    g = np.full((64, 64), 128, np.uint8)          # flat gray: no edges, no clipping
    noisy = add_gaussian_noise(g, 20)
    err = lambda a: np.abs(a.astype(float) - g).mean()
    assert err(mean_filter(noisy)) < err(noisy)
    assert err(median_filter(noisy)) < err(noisy)
    assert mean_filter(noisy).shape == g.shape


def test_histogram_equalization():
    low_contrast = (np.random.default_rng(0).integers(100, 140, (64, 64))).astype(np.uint8)
    eq = histogram_equalization(low_contrast)
    assert eq.max() - eq.min() > low_contrast.max() - low_contrast.min()


def test_edge_detectors_find_the_square():
    g = synthetic_image()
    for fn in (sobel.sobel_edge_detection, prewitt.prewitt_edge_detection,
               log_edge.log_edge_detection):
        mag, edges = fn(g)
        assert edges.shape == g.shape and set(np.unique(edges)) <= {0, 255}
        assert edges[16:48, 14:18].any() and edges[14:18, 16:48].any()   # square border found
        assert not edges[24:40, 24:40].any()                              # flat inside = no edge


def test_same_threshold_rule_for_all_detectors():
    assert sobel.THRESH_RATIO == prewitt.THRESH_RATIO == log_edge.THRESH_RATIO


def test_full_pipeline():
    with tempfile.TemporaryDirectory() as d:
        res = pipeline.run_pipeline(results_dir=d, log=lambda m: None)
        assert len(res["sources"]) == 10                       # Gray + 3 levels x 3
        assert len(res["inputs"]) == 20                        # + equalized versions
        assert "Noise_low_eq" in res["edges"]                  # equalized images reach edge detection
        assert len(res["stats"]) == 20 * 3
        assert (Path(d) / "edge_stats.csv").exists()
        assert (Path(d) / "Edges" / "Sobel_Gray_edges.png").exists()
        assert (Path(d) / "Histogram_Results" / "Gray_hist_compare.png").exists()
        # more noise -> edges drift further from the clean edges (before filtering)
        m = {(n, dt): match for n, dt, p, match in res["stats"]}
        for det in pipeline.DETECTORS:
            assert m[("Noise_low", det)] > m[("Noise_high", det)]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as e:
            failed += 1
            print("FAIL", t.__name__, "->", repr(e))
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
