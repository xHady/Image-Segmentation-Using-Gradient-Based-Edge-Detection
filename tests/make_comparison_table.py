"""Member 10 - Prints the comparison tables (Sobel / Prewitt / LoG x noise level) for the report.
Run:  python tests/make_comparison_table.py     (reads results/edge_stats.csv, run main.py first)
"""
import csv
from pathlib import Path

CSV = Path(__file__).resolve().parent.parent / "results" / "edge_stats.csv"
DETS = ["Sobel", "Prewitt", "LoG"]
LEVELS = [("No noise", "Gray"), ("Low noise", "Noise_low"),
          ("Medium noise", "Noise_medium"), ("High noise", "Noise_high")]

rows = {(r["source"], r["detector"]): r for r in csv.DictReader(open(CSV, encoding="utf-8"))}


def table(title, column, suffix="", prefix_map=None):
    print(f"\n{title}")
    print(f"{'':14}" + "".join(f"{d:>10}" for d in DETS))
    for label, name in LEVELS:
        if prefix_map:
            name = prefix_map(name)
        print(f"{label:14}" + "".join(f"{float(rows[(name + suffix, d)][column]):>10.1f}" for d in DETS))


table("Edge match with clean image edges (%), noisy images - higher is better",
      "match_with_clean_percent")
table("Edge match (%), after MEAN filter", "match_with_clean_percent",
      prefix_map=lambda n: n.replace("Noise_", "Mean_") if n != "Gray" else n)
table("Edge match (%), after MEDIAN filter", "match_with_clean_percent",
      prefix_map=lambda n: n.replace("Noise_", "Median_") if n != "Gray" else n)
table("Edge match (%), noisy images + histogram equalization", "match_with_clean_percent",
      suffix="_eq")
table("Edge pixels (%) of the image, noisy images (too many = noise detected as edges)",
      "edge_pixels_percent")
