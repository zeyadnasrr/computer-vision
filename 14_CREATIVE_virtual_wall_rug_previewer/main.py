import argparse
import json
import cv2
import numpy as np
from utils import order_points, gray_world_white_balance


def preview_art(room_path: str, art_path: str, corners: list, out_path: str = "room_preview.png") -> None:
    room = cv2.imread(room_path)
    art = gray_world_white_balance(cv2.imread(art_path))
    dst_pts = order_points(np.array(corners, dtype="float32"))
    h, w = art.shape[:2]
    src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(art, H, (room.shape[1], room.shape[0]))
    mask = np.zeros(room.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    inv_mask = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(room, room, mask=inv_mask)
    fg = cv2.bitwise_and(warped, warped, mask=mask)
    out = cv2.add(bg, fg)
    cv2.imwrite(out_path, out)
    print(f"Saved virtual preview to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", required=True)
    parser.add_argument("--art", required=True)
    parser.add_argument("--corners", required=True)
    parser.add_argument("--out", default="room_preview.png")
    args = parser.parse_args()
    preview_art(args.room, args.art, json.loads(args.corners), args.out)
