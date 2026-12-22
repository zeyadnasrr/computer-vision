# Ring-Road Lane & Vehicle-Edge Detector

Classical, explainable lane-marking detector for Cairo Ring-Road-style dashcam footage using Canny edges, trapezoidal ROI masking, HoughLinesP, slope separation, and temporal smoothing.

## Key Metric / Technique
Real-time slope-filtered HoughLinesP with exponential moving average smoothing

## How to run
```bash
pip install -r requirements.txt
python main.py --help
```

## Built with
Python • OpenCV • NumPy • (PyTorch / Streamlit where applicable)
