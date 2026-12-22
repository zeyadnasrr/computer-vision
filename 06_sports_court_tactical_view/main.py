import argparse
import json
import cv2
import numpy as np
from utils import four_point_transform


def warp_court(image_path: str, corners: list, out_path: str = "tactical_view.png") -> None:
    img = cv2.imread(image_path)
    pts = np.array(corners, dtype="float32")
    top_down = four_point_transform(img, pts)
    cv2.imwrite(out_path, top_down)
    print(f"Saved top-down tactical view to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--corners", required=True, help='JSON list of 4 court corners [[x,y],...]')
    parser.add_argument("--out", default="tactical_view.png")
    args = parser.parse_args()
    warp_court(args.image, json.loads(args.corners), args.out)
