# Automated Bubble-Sheet Exam Grader

Grade MCQ bubble sheets from a photographed scan via homography rectification, adaptive thresholding, bubble contour detection, and filled-ratio scoring.

## Key Metric / Technique
Per-question filled-pixel ratio with ambiguous-mark flagging

## How to run
```bash
pip install -r requirements.txt
python main.py --help
```

## Built with
Python • OpenCV • NumPy • (PyTorch / Streamlit where applicable)
