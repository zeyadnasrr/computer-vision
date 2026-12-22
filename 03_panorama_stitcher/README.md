# Landmark & Campus Panorama Stitcher

Stitch overlapping photos of an Egyptian landmark or campus into a seamless panorama using SIFT/ORB feature matching, Lowe's ratio test, RANSAC homography, and blending.

## Key Metric / Technique
SIFT + Lowe's ratio test (0.75) + RANSAC homography estimation

## How to run
```bash
pip install -r requirements.txt
python main.py --help
```

## Built with
Python • OpenCV • NumPy • (PyTorch / Streamlit where applicable)
