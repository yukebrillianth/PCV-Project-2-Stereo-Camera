"""
LANGKAH 5 - Pilih rentang warna (HSV) objek yang dipegang.

Cara pakai:
  1. Geser trackbar "frame" ke saat objek terlihat jelas.
  2. KLIK pada objek -> rentang HSV dihitung otomatis dari sekitar titik klik.
  3. Rapikan dengan trackbar H/S/V sampai jendela "mask" hanya berisi objek.
  4. Tekan S untuk menyimpan (result/warna_objek.json), Q untuk keluar.
Jika H min > H max, rentang hue dianggap melingkar (untuk warna merah).
"""
import argparse
import json
import os

import cv2
import numpy as np

import config as C
from common import StereoCalib, split_sbs, color_mask, largest_contour, put_text, ensure_dir, load_color

WIN = "pilih warna (klik objek)"
NAMES = ["H min", "H max", "S min", "S max", "V min", "V max"]
MAXV = [179, 179, 255, 255, 255, 255]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--calib", default=C.CALIB_FILE)
    ap.add_argument("--out", default=C.OBJECT_COLOR_FILE)
    args = ap.parse_args()

    calib = StereoCalib(args.calib)
    cap = cv2.VideoCapture(args.video)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames <= 0:
        raise SystemExit("Video tidak bisa dibaca.")

    state = {"frame": None, "idx": -1}

    def load(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            l, r = split_sbs(fr)
            calib.check_frame(l)
            state["frame"], _ = calib.rectify(l, r)
            state["idx"] = i

    cv2.namedWindow(WIN)
    cv2.namedWindow("mask")
    cv2.createTrackbar("frame", WIN, min(n_frames - 1, n_frames // 2), max(n_frames - 1, 1), lambda v: None)
    old = load_color(args.out) or {"lower": [35, 80, 60], "upper": [85, 255, 255]}
    init = [old["lower"][0], old["upper"][0], old["lower"][1], old["upper"][1], old["lower"][2], old["upper"][2]]
    for n, m, v in zip(NAMES, MAXV, init):
        cv2.createTrackbar(n, "mask", int(v), m, lambda v: None)

    def on_click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or state["frame"] is None:
            return
        hsv = cv2.cvtColor(cv2.GaussianBlur(state["frame"], (5, 5), 0), cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 6):y + 7, max(0, x - 6):x + 7].reshape(-1, 3).astype(np.float64)
        ang = patch[:, 0] * (2 * np.pi / 180.0)          # hue OpenCV 0..179 = 0..358 derajat
        h = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360) / 2.0
        s_lo = max(40, int(np.percentile(patch[:, 1], 5)) - 40)
        v_lo = max(30, int(np.percentile(patch[:, 2], 5)) - 50)
        vals = [int(round(h - 12)) % 180, int(round(h + 12)) % 180, s_lo, 255, v_lo, 255]
        for n, v in zip(NAMES, vals):
            cv2.setTrackbarPos(n, "mask", v)
        print(f"Klik ({x},{y}): hue~{h:.0f} -> {vals}")

    cv2.setMouseCallback(WIN, on_click)

    while True:
        i = cv2.getTrackbarPos("frame", WIN)
        if i != state["idx"]:
            load(i)
        if state["frame"] is None:
            break
        v = [cv2.getTrackbarPos(n, "mask") for n in NAMES]
        cfg = {"lower": [v[0], v[2], v[4]], "upper": [v[1], v[3], v[5]]}
        mask = color_mask(state["frame"], cfg)
        vis = state["frame"].copy()
        c = largest_contour(mask, C.MIN_OBJECT_AREA_PX)
        if c is not None:
            box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.int32)
            cv2.drawContours(vis, [box], -1, (255, 0, 255), 2)
        put_text(vis, "klik objek | S=simpan | Q=keluar", (10, 25))
        cv2.imshow(WIN, vis)
        cv2.imshow("mask", mask)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            ensure_dir(os.path.dirname(args.out))
            with open(args.out, "w") as fh:
                json.dump(cfg, fh, indent=2)
            print(f"Disimpan ke {args.out}: {cfg}")
        if key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
