import cv2
import numpy as np


def run_focus_monitor(camera_index: int = 0, max_frames: int = 120) -> None:
    cap = cv2.VideoCapture(camera_index)
    ret, prev = cap.read()
    if not ret:
        print("No webcam detected.")
        return
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    focused_frames = 0
    total = 0

    while total < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        if float(np.mean(mag)) < 1.2:
            focused_frames += 1
        prev_gray = gray
        total += 1

    cap.release()
    print(f"Focus Score: {100.0 * focused_frames / max(total, 1):.1f}% ({focused_frames}/{total} frames)")


if __name__ == "__main__":
    run_focus_monitor()
