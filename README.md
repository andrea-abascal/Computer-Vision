# Computer Vision

Course exercises in classical computer vision with Python and OpenCV: image formation, filtering, segmentation and motion.

## Contents

| Script | Topic |
|---|---|
| `1_01_memory_and_color.py` | Image memory layout and color spaces |
| `1_02_capture.py`, `1_02_capture_save.py` | Webcam capture, focal-length estimation, saving frames |
| `1_03_enhancing.py` | Histogram equalization |
| `1_04_sampling.py`, `RGBSampling.py` | Sampling and image pyramids |
| `1_05_filtering.py` | Spatial filters (smoothing, sharpening) |
| `1_06_iir_fir.py` | IIR and FIR filters |
| `1_07_edge_detection.py` | Edge detection (Canny, gradients) |
| `2_03_otsu.py` | Otsu thresholding, implemented from scratch |
| `2_04_open_close.py` | Morphological opening and closing |
| `2_05_otsu_distance_map.py` | Distance transform and labeling of segmented objects |
| `2_07_optical_flow-1.py` | Optical flow: sparse Lucas–Kanade, dense LK, Farnebäck, RLOF |

Results (histograms, segmentation pipelines and optical-flow comparisons) are in [`results_2/`](results_2).

## Setup

```bash
pip install opencv-contrib-python numpy matplotlib
python 2_07_optical_flow-1.py
```

Most scripts read an image or video path defined at the top of the file. Edit it to point to your own data.
