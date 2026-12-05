"""
LANGKAH 3 - Bukti rektifikasi: titik yang sama berada di baris yang sama.

Mode 1 (default)  : pakai satu pasangan gambar chessboard dari dataset.
                    Sudut-sudut papan dideteksi di kiri & kanan, lalu
                    dihitung selisih baris |y_kiri - y_kanan| sebelum dan
                    sesudah rektifikasi.
Mode 2 (--video)  : pakai satu frame video rekaman. Titik dicocokkan dengan
                    ORB (fitur), lalu selisih barisnya dihitung.

Output gambar (garis horizontal hijau + garis penghubung titik yang sama):
  hasil/rektifikasi_sebelum.png, hasil/rektifikasi_sesudah.png
"""
import argparse
import glob
import os

import cv2
import numpy as np

import config as C
from common import StereoCalib, split_sbs, put_text, ensure_dir


def draw_pair(img_l, img_r, pts_l, pts_r, title, step=40):
    view = np.hstack((img_l, img_r))
    w = img_l.shape[1]
    for y in range(step // 2, view.shape[0], step):
        cv2.line(view, (0, y), (view.shape[1] - 1, y), (0, 255, 0), 1)
    rng = np.random.default_rng(0)
    for (xl, yl), (xr, yr) in zip(pts_l, pts_r):
        col = tuple(int(c) for c in rng.integers(64, 256, 3))
        cv2.circle(view, (int(round(xl)), int(round(yl))), 3, col, -1)
        cv2.circle(view, (int(round(xr)) + w, int(round(yr))), 3, col, -1)
        cv2.line(view, (int(round(xl)), int(round(yl))), (int(round(xr)) + w, int(round(yr))), col, 1)
    put_text(view, title, (10, 25), (0, 255, 255), 0.65, 2)
    return view


def orb_matches(img_l, img_r, min_dx, max_dx):
    orb = cv2.ORB_create(3000)
    g_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    k_l, d_l = orb.detectAndCompute(g_l, None)
    k_r, d_r = orb.detectAndCompute(g_r, None)
    if d_l is None or d_r is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d_l, d_r, k=2)
    pl, pr = [], []
    for pair in knn:
        if len(pair) < 2 or pair[0].distance > 0.75 * pair[1].distance:   # uji rasio Lowe
            continue
        m = pair[0]
        a, b = k_l[m.queryIdx].pt, k_r[m.trainIdx].pt
        # Saringan HANYA arah horizontal (disparity masuk akal) agar penilaian dy tidak bias
        if min_dx <= a[0] - b[0] <= max_dx:
            pl.append(a)
            pr.append(b)
    return np.array(pl).reshape(-1, 2), np.array(pr).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=C.CALIB_FILE)
    ap.add_argument("--dataset", default=C.DATASET_DIR)
    ap.add_argument("--pair", default=None, help="nama file pasangan, misal 0005.png (default: tengah dataset)")
    ap.add_argument("--video", default=None, help="pakai frame dari video side-by-side")
    ap.add_argument("--t", type=float, default=3.0, help="detik frame video yang dipakai")
    ap.add_argument("--out-dir", default=C.OUTPUT_DIR)
    args = ap.parse_args()

    calib = StereoCalib(args.calib)
    ensure_dir(args.out_dir)

    if args.video:
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_MSEC, args.t * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit("Gagal membaca frame video.")
        raw_l, raw_r = split_sbs(frame)
        calib.check_frame(raw_l)
        rect_l, rect_r = calib.rectify(raw_l, raw_r)
        max_dx = calib.disparity_for_depth(C.MIN_DISTANCE_CM) * 1.2
        b_l, b_r = orb_matches(raw_l, raw_r, -40, max_dx * 1.5 + 40)
        a_l, a_r = orb_matches(rect_l, rect_r, -2, max_dx)
        src = f"{os.path.basename(args.video)} t={args.t}s (ORB)"
    else:
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.dataset, "left", "*.png")))
        names = [n for n in names if os.path.isfile(os.path.join(args.dataset, "right", n))]
        if not names:
            raise SystemExit("Dataset kosong.")
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)

        def corners(img):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ok, c = cv2.findChessboardCorners(g, C.PATTERN_SIZE, flags)
            if not ok:
                return None
            return cv2.cornerSubPix(g, c, (5, 5), (-1, -1), crit).reshape(-1, 2)

        def same_dir(cl, cr):
            return cr if np.dot(cl[-1] - cl[0], cr[-1] - cr[0]) >= 0 else cr[::-1].copy()

        # Mulai dari pasangan tengah; jika papan terpotong setelah rektifikasi
        # (tepi gambar ikut di-crop), coba pasangan lain.
        mid = len(names) // 2
        order = [args.pair] if args.pair else sorted(names, key=lambda n: abs(names.index(n) - mid))
        found = None
        for name in order:
            raw_l = cv2.imread(os.path.join(args.dataset, "left", name))
            raw_r = cv2.imread(os.path.join(args.dataset, "right", name))
            if raw_l is None or raw_r is None:
                continue
            calib.check_frame(raw_l)
            rect_l, rect_r = calib.rectify(raw_l, raw_r)
            b_l, b_r = corners(raw_l), corners(raw_r)
            a_l, a_r = corners(rect_l), corners(rect_r)
            if all(x is not None for x in (b_l, b_r, a_l, a_r)):
                found = name
                break
        if found is None:
            raise SystemExit("Papan tidak terdeteksi utuh di pasangan mana pun (sebelum & sesudah rektifikasi).")
        name = found
        b_r, a_r = same_dir(b_l, b_r), same_dir(a_l, a_r)
        src = f"chessboard {name}"

    def stats(pl, pr):
        if len(pl) == 0:
            return "tidak ada titik cocok", None
        dy = np.abs(pl[:, 1] - pr[:, 1])
        # Pada mode ORB sebagian kecil pasangan pasti salah cocok, jadi median lebih jujur dari rata-rata
        mean_txt = "" if args.video else f"rata2={dy.mean():.2f}px  "
        return (f"n={len(dy)}  |dy| median={np.median(dy):.2f}px  {mean_txt}"
                f"<=1px: {100 * np.mean(dy <= 1):.0f}%"), dy

    s_b, _ = stats(b_l, b_r)
    s_a, _ = stats(a_l, a_r)
    print(f"Sumber: {src}")
    print(f"SEBELUM rektifikasi: {s_b}")
    print(f"SESUDAH rektifikasi: {s_a}")

    sub = 1 if len(a_l) <= 60 else max(1, len(a_l) // 60)
    sub_b = 1 if len(b_l) <= 60 else max(1, len(b_l) // 60)
    before = draw_pair(raw_l, raw_r, b_l[::sub_b], b_r[::sub_b], f"SEBELUM rektifikasi | {s_b}")
    after = draw_pair(rect_l, rect_r, a_l[::sub], a_r[::sub], f"SESUDAH rektifikasi | {s_a}")
    p_b = os.path.join(args.out_dir, "rektifikasi_sebelum.png")
    p_a = os.path.join(args.out_dir, "rektifikasi_sesudah.png")
    cv2.imwrite(p_b, before)
    cv2.imwrite(p_a, after)
    print(f"Gambar disimpan: {p_b}, {p_a}")


if __name__ == "__main__":
    main()
