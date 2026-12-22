import argparse
import json
import cv2
import numpy as np


def grade_sheet(image_path: str, answer_key: dict, num_choices: int = 4) -> None:
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubble_cnts = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        ar = w / float(h)
        if w >= 18 and h >= 18 and 0.8 <= ar <= 1.2:
            bubble_cnts.append(c)

    bubble_cnts = sorted(bubble_cnts, key=lambda c: cv2.boundingRect(c)[1])
    score = 0
    for q_idx in range(0, len(bubble_cnts), num_choices):
        row = sorted(bubble_cnts[q_idx:q_idx + num_choices], key=lambda c: cv2.boundingRect(c)[0])
        if len(row) != num_choices:
            continue
        ratios = []
        for c in row:
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            filled = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
            ratios.append(filled / (cv2.countNonZero(mask) + 1e-6))
        picked = int(np.argmax(ratios))
        q_num = str(q_idx // num_choices + 1)
        if ratios[picked] > 0.45 and str(picked) == str(answer_key.get(q_num)):
            score += 1
    print(f"Final score: {score}/{len(answer_key)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--key", default='{"1":0,"2":1,"3":2,"4":3}')
    args = parser.parse_args()
    grade_sheet(args.image, json.loads(args.key))
