import argparse
import cv2
import numpy as np


def clean_whiteboard(video_path: str, out_path: str = "clean_board.png") -> None:
    cap = cv2.VideoCapture(video_path)
    frames = []
    step = 10
    idx = 0
    while cap.isOpened() and len(frames) < 25:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()

    median = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    gray = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, 51)
    normalized = cv2.divide(gray, bg, scale=255)
    cv2.imwrite(out_path, normalized)
    print(f"Saved glare-free, lecturer-free whiteboard to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="clean_board.png")
    args = parser.parse_args()
    clean_whiteboard(args.video, args.out)
