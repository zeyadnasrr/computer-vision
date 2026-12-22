import argparse
import cv2
import numpy as np


def size_produce(image_path: str, px_per_cm: float = 40.0, out_path: str = "sized_produce.png") -> None:
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < 500:
            continue
        x, y, w, h = cv2.boundingRect(c)
        w_cm, h_cm = w / px_per_cm, h / px_per_cm
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(img, f"{w_cm:.1f}x{h_cm:.1f} cm", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    cv2.imwrite(out_path, img)
    print(f"Saved measured produce image to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--px_per_cm", type=float, default=40.0)
    parser.add_argument("--out", default="sized_produce.png")
    args = parser.parse_args()
    size_produce(args.image, args.px_per_cm, args.out)
