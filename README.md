# Image Segmentation Using Gradient-Based Edge Detection

Digital Image Processing project - team of 10.
Pipeline: Original -> Gray -> Gaussian noise (low / medium / high) -> Mean & Median filter
-> Histogram equalization -> Edge detection (Sobel, Prewitt, LoG).

## Setup
    pip install -r requirements.txt
Tkinter is needed for the GUI. It comes with Python on Windows/macOS.
On Linux: `sudo apt install python3-tk`.

## Run
    python main.py                      # open the GUI (press Run)
    python main.py --cli [image]        # run without GUI
    python tests/test_pipeline.py       # run the tests
    python tests/make_comparison_table.py   # print the comparison tables for the report

Default input image: `images/input/Apple.png`. Big images are shrunk so the longest side is 512 px (fast).

## Folder structure
    main.py              entry point
    src/                 image_io, noise, mean_filter, median_filter, histogram,
                         sobel, prewitt, log_edge, pipeline
    gui/app.py           Tkinter GUI
    images/input/        input images
    results/             all outputs (created when you run)
    tests/               tests + comparison table script
    report/              final report

## Settings used (same for every image so the comparison is fair)
- Noise: Gaussian, mean 0, sigma = 10 / 20 / 30, fixed seed 42
- Mean filter 3x3 (manual, reflect border), Median filter 3x3
- Edge detectors: Sobel 3x3, Prewitt 3x3, LoG (Gaussian sigma 1.4 + Laplacian + zero-crossing)
- ONE threshold rule for all three detectors: response > 0.7 x 99th percentile
- Histogram equalization is applied to the gray / noisy / filtered images, and edge detection runs
  on both the normal and the equalized ("_eq") versions.

## Outputs in results/
`Noise_*`, `Mean_*`, `Median_*`, `Histogram_Results/`, `Edges/`, `filter_settings.txt`,
`edge_stats.csv` (edge pixels % and how well the edges match the clean-image edges).
