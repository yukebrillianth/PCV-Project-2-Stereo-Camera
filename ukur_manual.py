"""
Pengukuran MANUAL (cadangan / validasi hasil otomatis).

Klik dua titik pada gambar kiri yang sudah direktifikasi, misal ubun-ubun
dan telapak kaki, atau dua ujung sisi objek. Jarak Z diambil dari median
disparity di sekitar TITIK TENGAH kedua klik (yang berada di badan/objek),
lalu panjang = jarak_piksel * Z / f.

Kontrol: trackbar "frame" untuk memilih frame, klik 2 titik per ukuran,
U = hapus ukuran terakhir, C = hapus semua, S = simpan gambar + JSON, Q = keluar.
"""
import argparse
import json
import os

import cv2
import numpy as np

import config as C
from common import StereoCalib, split_sbs, create_sgbm, compute_disparity, put_text, ensure_dir

WIN = "ukur manual"


def depth_at(disp, calib, x, y):
    for r in (7, 15, 30):
        win = disp[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        v = win[win > 0]
        if v.size >= 10:
            return calib.depth(float(np.median(v)))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--calib", default=C.CALIB_FILE)
    ap.add_argument("--out-dir", default=C.OUTPUT_DIR)
    args = ap.parse_args()

    calib = StereoCalib(args.calib)
    sgbm, _ = create_sgbm(calib)
    cap = cv2.VideoCapture(args.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        raise SystemExit("Video tidak bisa dibaca.")
    st = {"idx": -1, "img": None, "disp": None, "clicks": [], "meas": []}

    def load(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            return
        l, r = split_sbs(fr)
        calib.check_frame(l)
        rl, rr = calib.rectify(l, r)
        disp = compute_disparity(sgbm, rl, rr)
        disp[calib.invalid_l > 0] = 0
        st.update(idx=i, img=rl, disp=disp, clicks=[], meas=[])

    def on_mouse(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN or st["img"] is None:
            return
        st["clicks"].append((x, y))
        if len(st["clicks"]) == 2:
            (x1, y1), (x2, y2) = st["clicks"]
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            z = depth_at(st["disp"], calib, mx, my)
            px = float(np.hypot(x2 - x1, y2 - y1))
            cm = calib.px_to_cm(px, z) if z else None
            st["meas"].append({"p1": [x1, y1], "p2": [x2, y2], "pixel": round(px, 2),
                               "z_cm": None if z is None else round(z, 2),
                               "panjang_cm": None if cm is None else round(cm, 2)})
            print(f"Ukuran #{len(st['meas'])}: {px:.1f} px, Z={z if z is None else round(z, 1)} cm "
                  f"-> {cm if cm is None else round(cm, 2)} cm")
            st["clicks"] = []

    cv2.namedWindow(WIN)
    cv2.createTrackbar("frame", WIN, n // 2, max(n - 1, 1), lambda v: None)
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        i = cv2.getTrackbarPos("frame", WIN)
        if i != st["idx"]:
            load(i)
        if st["img"] is None:
            break
        vis = st["img"].copy()
        for k, m in enumerate(st["meas"], 1):
            p1, p2 = tuple(m["p1"]), tuple(m["p2"])
            cv2.line(vis, p1, p2, (0, 255, 255), 2)
            for p in (p1, p2):
                cv2.circle(vis, p, 4, (0, 0, 255), -1)
            txt = f"#{k}: {m['panjang_cm']:.1f} cm" if m["panjang_cm"] else f"#{k}: Z tidak valid"
            put_text(vis, txt, (p2[0] + 6, p2[1]), (0, 255, 255))
        for p in st["clicks"]:
            cv2.circle(vis, p, 4, (0, 0, 255), -1)
        put_text(vis, "klik 2 titik | U=undo C=clear S=simpan Q=keluar", (10, 25))
        cv2.imshow(WIN, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and st["meas"]:
            st["meas"].pop()
        elif key == ord("c"):
            st["meas"], st["clicks"] = [], []
        elif key == ord("s"):
            ensure_dir(args.out_dir)
            base = os.path.join(args.out_dir, f"manual_frame{st['idx']:05d}")
            cv2.imwrite(base + ".png", vis)
            with open(base + ".json", "w") as fh:
                json.dump({"video": os.path.basename(args.video), "frame": st["idx"],
                           "ukuran": st["meas"]}, fh, indent=2)
            print(f"Disimpan: {base}.png / .json")
        elif key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
