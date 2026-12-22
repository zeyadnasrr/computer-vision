# Automatic Document & ID Scanner

Rectify angled photos of pages or ID cards into flat, clean scans using Canny edges, contour/corner detection, homography warpPerspective, and adaptive thresholding.

## Key Metric / Technique
Auto-detected 4-corner perspective warp with adaptive Gaussian thresholding

## How to run
```bash
pip install -r requirements.txt
python main.py --help
```

## Built with
Python • OpenCV • NumPy • (PyTorch / Streamlit where applicable)
