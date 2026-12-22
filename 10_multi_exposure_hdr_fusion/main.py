import argparse
import cv2
import numpy as np


def fuse_hdr(image_paths: list, out_path: str = "hdr_fused.png") -> None:
    imgs = [cv2.imread(p) for p in image_paths]
    merge_mertens = cv2.createMergeMertens()
    res = merge_mertens.process(imgs)
    res_8bit = np.clip(res * 255, 0, 255).astype("uint8")
    cv2.imwrite(out_path, res_8bit)
    print(f"Saved HDR fused image to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--out", default="hdr_fused.png")
    args = parser.parse_args()
    fuse_hdr(args.images, args.out)
