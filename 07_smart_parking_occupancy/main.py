import argparse
import json
import cv2
import numpy as np


def analyze_parking(video_path: str, bays: list, edge_thresh: float = 0.08) -> None:
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        occupied = 0
        for idx, (x, y, w, h) in enumerate(bays):
            roi = edges[y:y + h, x:x + w]
            density = np.count_nonzero(roi) / float(w * h + 1e-6)
            is_occ = density > edge_thresh
            occupied += int(is_occ)
            color = (0, 0, 255) if is_occ else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"Occupied: {occupied}/{len(bays)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        break
    cap.release()
    cv2.imwrite("parking_sample.png", frame)
    print(f"Processed sample frame: {occupied}/{len(bays)} occupied -> parking_sample.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--bays", default="[[50,50,120,80],[200,50,120,80]]")
    args = parser.parse_args()
    analyze_parking(args.video, json.loads(args.bays))
