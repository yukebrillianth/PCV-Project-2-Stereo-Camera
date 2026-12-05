"""
Validasi kalibrasi secara live: ukur papan chessboard yang ukurannya sudah diketahui.

  python tools/cek_ukur_papan.py

Sudut papan dideteksi di gambar kiri dan kanan yang sudah direktifikasi.
Untuk tiap sudut: disparity d = x_kiri - x_kanan, jarak Z = f*B/d, lalu
koordinat 3D X = (x-cx)*Z/f, Y = (y-cy)*Z/f. Dari titik 3D dihitung:
  - sisi kotak rata-rata (harus = SQUARE_SIZE_CM),
  - lebar dan tinggi papan antar-sudut terluar,
  - jarak papan ke kamera (bandingkan dengan meteran).
Pegang papan diam dan menghadap kamera. Klik jendela dulu sebelum menekan tombol.
  S = simpan hasil ke hasil/validasi_papan.csv (beserta gambar), Q/ESC = keluar.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from common import StereoCalib, open_stereo, read_stereo, put_text  # noqa: E402

FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def corners(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(g, C.PATTERN_SIZE, FLAGS)
    if not ok:
        return None
    c = cv2.cornerSubPix(g, c, (5, 5), (-1, -1), CRIT)
    return np.asarray(c, np.float32).reshape(-1, 2)


def measure(calib, cl, cr):
    # samakan urutan sudut kiri-kanan (papan 8x6 simetris 180 derajat)
    if np.dot(cl[-1] - cl[0], cr[-1] - cr[0]) < 0:
        cr = cr[::-1].copy()
    d = cl[:, 0] - cr[:, 0]
    if np.any(d <= 0):
        return None
    z = calib.depth(d)
    X = np.stack([(cl[:, 0] - calib.cx) * z / calib.f,
                  (cl[:, 1] - calib.cy) * z / calib.f, z], axis=1)
    cols, rows = C.PATTERN_SIZE
    P = X.reshape(rows, cols, 3)
    sq = np.concatenate([np.linalg.norm(np.diff(P, axis=1), axis=2).ravel(),
                         np.linalg.norm(np.diff(P, axis=0), axis=2).ravel()])
    width = np.mean([np.linalg.norm(P[r, -1] - P[r, 0]) for r in range(rows)])
    height = np.mean([np.linalg.norm(P[-1, c] - P[0, c]) for c in range(cols)])
    dy = float(np.median(np.abs(cl[:, 1] - cr[:, 1])))
    return {"z": float(np.median(z)), "kotak": float(np.median(sq)), "lebar": float(width),
            "tinggi": float(height), "disp": float(np.median(d)), "dy": dy}


def main():
    calib = StereoCalib()
    cap_l, cap_r = open_stereo()
    cols, rows = C.PATTERN_SIZE
    true_w, true_h = (cols - 1) * C.SQUARE_SIZE_CM, (rows - 1) * C.SQUARE_SIZE_CM
    out_csv = os.path.join(C.OUTPUT_DIR, "validasi_papan.csv")
    hist = []
    n_saved = 0
    while True:
        ok, f_l, f_r = read_stereo(cap_l, cap_r)
        if not ok:
            print("Gagal membaca frame.")
            break
        rl, rr = calib.rectify(f_l, f_r)
        cl, cr = corners(rl), corners(rr)
        view = np.hstack((rl, rr))
        res = measure(calib, cl, cr) if cl is not None and cr is not None else None
        if res is None:
            hist = []
            put_text(view, "papan tidak terdeteksi di kedua kamera", (10, 30), (0, 0, 255), 0.7, 2)
        else:
            hist = (hist + [res])[-15:]
            m = {k: float(np.median([h[k] for h in hist])) for k in res}
            cv2.drawChessboardCorners(view[:, :rl.shape[1]], C.PATTERN_SIZE, cl.reshape(-1, 1, 2), True)

            def err(v, t):
                return (v - t) / t * 100

            col = (0, 255, 0) if abs(err(m["kotak"], C.SQUARE_SIZE_CM)) < 2 else (0, 165, 255)
            put_text(view, f"Z = {m['z']:.1f} cm   (d = {m['disp']:.1f} px)", (10, 30), (0, 255, 255), 0.7, 2)
            put_text(view, f"sisi kotak = {m['kotak']:.2f} cm  (asli {C.SQUARE_SIZE_CM}, "
                           f"{err(m['kotak'], C.SQUARE_SIZE_CM):+.1f}%)", (10, 60), col, 0.6, 2)
            put_text(view, f"lebar = {m['lebar']:.1f} cm (asli {true_w:.1f})  "
                           f"tinggi = {m['tinggi']:.1f} cm (asli {true_h:.1f})", (10, 88), col, 0.55, 1)
            put_text(view, f"|dy| = {m['dy']:.2f} px   rata-rata {len(hist)} frame", (10, 112))
        put_text(view, "klik jendela dulu | S = simpan | Q = keluar", (10, view.shape[0] - 12))
        cv2.imshow("Validasi: ukur papan chessboard", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and res is not None and len(hist) >= 5:
            new = not os.path.isfile(out_csv)
            with open(out_csv, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["waktu", "z_cm", "disparity_px", "sisi_kotak_cm", "sisi_asli_cm",
                                "lebar_cm", "lebar_asli_cm", "tinggi_cm", "tinggi_asli_cm", "dy_px"])
                w.writerow([time.strftime("%H:%M:%S"), f"{m['z']:.1f}", f"{m['disp']:.2f}", f"{m['kotak']:.3f}",
                            C.SQUARE_SIZE_CM, f"{m['lebar']:.2f}", true_w, f"{m['tinggi']:.2f}", true_h,
                            f"{m['dy']:.2f}"])
            n_saved += 1
            cv2.imwrite(os.path.join(C.OUTPUT_DIR, f"validasi_papan_{n_saved}.png"), view)
            print(f"Tersimpan #{n_saved}: Z={m['z']:.1f} cm, kotak={m['kotak']:.2f} cm, "
                  f"lebar={m['lebar']:.1f} cm, tinggi={m['tinggi']:.1f} cm")
        if key in (ord("q"), 27):
            break
    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
