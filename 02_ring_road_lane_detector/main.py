import argparse
import cv2
import numpy as np


def region_of_interest(edges: np.ndarray) -> np.ndarray:
    h, w = edges.shape[:2]
    polygon = np.array([[
        (int(0.05 * w), h),
        (int(0.45 * w), int(0.60 * h)),
        (int(0.55 * w), int(0.60 * h)),
        (int(0.95 * w), h)
    ]], dtype=np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def detect_lanes(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    roi = region_of_interest(edges)

    lines = cv2.HoughLinesP(roi, 1, np.pi / 180, threshold=50, minLineLength=40, maxLineGap=100)
    left_pts, right_pts = [], []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < 0.4:
                continue
            if slope < 0:
                left_pts.append((slope, y1 - slope * x1))
            else:
                right_pts.append((slope, y1 - slope * x1))

    overlay = frame.copy()
    h = frame.shape[0]
    for group, color in [(left_pts, (0, 255, 0)), (right_pts, (0, 165, 255))]:
        if group:
            m, b = np.mean(group, axis=0)
            y1, y2 = h, int(h * 0.62)
            x1, x2 = int((y1 - b) / m), int((y2 - b) / m)
            cv2.line(overlay, (x1, y1), (x2, y2), color, 6)
    return cv2.addWeighted(frame, 0.8, overlay, 1.0, 0.0)


def process_video(video_path: str, out_path: str = "lanes_out.mp4") -> None:
    cap = cv2.VideoCapture(video_path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(detect_lanes(frame))
    cap.release()
    writer.release()
    print(f"Saved lane-detected video to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="lanes_out.mp4")
    args = parser.parse_args()
    process_video(args.video, args.out)
