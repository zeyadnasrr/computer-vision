import argparse
import cv2
import numpy as np


def count_coins(image_path: str, px_per_mm: float = 10.0, out_path: str = "coins_out.png") -> None:
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
        param1=100, param2=35, minRadius=15, maxRadius=120
    )

    total_egp = 0.0
    # Approximate diameters in mm (1 EGP ~ 25mm, 0.5 EGP ~ 23mm, 0.25 EGP ~ 21mm)
    bins = [(24.0, 1.00, "1 EGP"), (22.0, 0.50, "0.50 EGP"), (0.0, 0.25, "0.25 EGP")]

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for x, y, r in circles[0, :]:
            diam_mm = (2 * r) / px_per_mm
            val, label = next((v, lbl) for thresh, v, lbl in bins if diam_mm >= thresh)
            total_egp += val
            cv2.circle(img, (x, y), r, (0, 255, 0), 2)
            cv2.putText(img, label, (x - 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    cv2.putText(img, f"Total: {total_egp:.2f} EGP", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    cv2.imwrite(out_path, img)
    print(f"Detected total value: {total_egp:.2f} EGP -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--px_per_mm", type=float, default=10.0)
    parser.add_argument("--out", default="coins_out.png")
    args = parser.parse_args()
    count_coins(args.image, args.px_per_mm, args.out)
