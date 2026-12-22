import argparse
import cv2
import numpy as np


def stitch_pair(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]

    if len(good) < 4:
        raise ValueError("Not enough good matches to compute homography.")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(mask.sum())
    print(f"RANSAC inliers: {inliers}/{len(good)} ({100.0 * inliers / len(good):.1f}%)")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    pano = cv2.warpPerspective(img1, H, (w1 + w2, max(h1, h2)))
    pano[0:h2, 0:w2] = img2
    return pano


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", required=True, help="Ordered list of overlapping images")
    parser.add_argument("--out", default="panorama.png")
    args = parser.parse_args()

    result = cv2.imread(args.images[0])
    for path in args.images[1:]:
        nxt = cv2.imread(path)
        result = stitch_pair(nxt, result)
    cv2.imwrite(args.out, result)
    print(f"Saved panorama to {args.out}")
