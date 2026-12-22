import argparse
import cv2
from utils import gray_world_white_balance


def enhance_tag(image_path: str, out_path: str = "enhanced_tag.png") -> None:
    img = cv2.imread(image_path)
    wb = gray_world_white_balance(img)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    cv2.imwrite(out_path, merged)
    print(f"Saved enhanced tag image to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="enhanced_tag.png")
    args = parser.parse_args()
    enhance_tag(args.image, args.out)
