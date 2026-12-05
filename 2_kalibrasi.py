"""
LANGKAH 2 - Kalibrasi tiap kamera + kalibrasi stereo + rektifikasi.

Input : dataset/left/*.png dan dataset/right/*.png (nama file berpasangan)
Output: result/stereo_calibration.yaml dan hasil/laporan_kalibrasi.md
"""
import argparse
import glob
import os

import cv2
import numpy as np

import config as C
from common import ensure_dir

SUBPIX_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def pair_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def find_corners(gray):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, C.PATTERN_SIZE, flags)
    if not found:
        return None
    # Jendela sub-piksel disesuaikan dengan ukuran kotak di gambar,
    # supaya tidak "melompat" ke sudut tetangga saat papan jauh.
    grid = np.asarray(corners).reshape(C.PATTERN_SIZE[1], C.PATTERN_SIZE[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
                  np.linalg.norm(np.diff(grid, axis=0), axis=2).min())
    half = int(np.clip(spacing * 0.4, 3, 11))
    corners = cv2.cornerSubPix(gray, corners, (half, half), (-1, -1), SUBPIX_CRIT)
    # OpenCV 4 mengembalikan (N,1,2), OpenCV 5 bisa (N,2): seragamkan ke (N,1,2)
    return np.asarray(corners, np.float32).reshape(-1, 1, 2)


def per_view_rms(objpts, imgpts, K, D, rvecs, tvecs):
    errs = []
    for o, i, r, t in zip(objpts, imgpts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, D)
        diff = proj.reshape(-1, 2) - i.reshape(-1, 2)
        errs.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    return np.array(errs)


def fmt(m, prec=4):
    return np.array2string(np.asarray(m), precision=prec, suppress_small=True, max_line_width=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=C.DATASET_DIR)
    ap.add_argument("--out", default=C.CALIB_FILE)
    ap.add_argument("--report", default=os.path.join(C.OUTPUT_DIR, "laporan_kalibrasi.md"))
    args = ap.parse_args()

    left = {os.path.basename(p): p for p in glob.glob(os.path.join(args.dataset, "left", "*.png"))}
    right = {os.path.basename(p): p for p in glob.glob(os.path.join(args.dataset, "right", "*.png"))}
    names = sorted(set(left) & set(right), key=pair_key)
    if not names:
        raise SystemExit("Tidak ada pasangan gambar di dataset/left dan dataset/right.")

    objp = np.zeros((C.PATTERN_SIZE[0] * C.PATTERN_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:C.PATTERN_SIZE[0], 0:C.PATTERN_SIZE[1]].T.reshape(-1, 2)
    objp *= C.SQUARE_SIZE_CM  # satuan cm -> T, baseline, dan jarak juga dalam cm

    obj_pts, pts_l, pts_r, used = [], [], [], []
    img_size = None
    for n in names:
        im_l, im_r = cv2.imread(left[n]), cv2.imread(right[n])
        if im_l is None or im_r is None:
            continue
        g_l = cv2.cvtColor(im_l, cv2.COLOR_BGR2GRAY)
        g_r = cv2.cvtColor(im_r, cv2.COLOR_BGR2GRAY)
        size = g_l.shape[::-1]
        if img_size is None:
            img_size = size
        if size != img_size or g_r.shape[::-1] != img_size:
            print(f"  lewati {n}: ukuran gambar berbeda")
            continue
        c_l, c_r = find_corners(g_l), find_corners(g_r)
        if c_l is None or c_r is None:
            print(f"  lewati {n}: papan tidak terdeteksi di kedua gambar")
            continue
        # Papan 8x6 sudut simetris 180 derajat: urutan sudut kiri & kanan
        # bisa terbalik. Samakan arahnya supaya titik ke-i = titik fisik yang sama.
        v_l = c_l[-1, 0] - c_l[0, 0]   # bentuk (N,1,2)
        v_r = c_r[-1, 0] - c_r[0, 0]
        if float(np.dot(v_l, v_r)) < 0:
            c_r = c_r[::-1].copy()
        obj_pts.append(objp)
        pts_l.append(c_l)
        pts_r.append(c_r)
        used.append(n)

    print(f"Pasangan valid: {len(used)} dari {len(names)}")
    if len(used) < 8:
        raise SystemExit("Minimal 8 pasangan valid dibutuhkan (disarankan 25-40).")

    mono_flags = cv2.CALIB_FIX_K3 if C.FIX_K3 else 0

    def calibrate_mono(o, i):
        return cv2.calibrateCamera(o, i, img_size, None, None, flags=mono_flags)

    # ---- kalibrasi tiap kamera + buang outlier
    rms_l, K1, D1, rv_l, tv_l = calibrate_mono(obj_pts, pts_l)
    rms_r, K2, D2, rv_r, tv_r = calibrate_mono(obj_pts, pts_r)
    e_l = per_view_rms(obj_pts, pts_l, K1, D1, rv_l, tv_l)
    e_r = per_view_rms(obj_pts, pts_r, K2, D2, rv_r, tv_r)
    keep = (e_l <= C.OUTLIER_RMS_PX) & (e_r <= C.OUTLIER_RMS_PX)
    removed = [n for n, k in zip(used, keep) if not k]
    if removed and keep.sum() >= 8:
        print(f"Membuang {len(removed)} pasangan dengan error > {C.OUTLIER_RMS_PX}px: {removed}")
        sel = np.flatnonzero(keep)
        obj_pts = [obj_pts[i] for i in sel]
        pts_l = [pts_l[i] for i in sel]
        pts_r = [pts_r[i] for i in sel]
        used = [used[i] for i in sel]
        rms_l, K1, D1, rv_l, tv_l = calibrate_mono(obj_pts, pts_l)
        rms_r, K2, D2, rv_r, tv_r = calibrate_mono(obj_pts, pts_r)
    elif removed:
        print("PERINGATAN: banyak pasangan ber-error tinggi, semua tetap dipakai. Ambil ulang dataset.")
        removed = []
    print(f"RMS kamera kiri : {rms_l:.4f} px")
    print(f"RMS kamera kanan: {rms_r:.4f} px")

    # ---- kalibrasi stereo (intrinsik dikunci, cari R dan T)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_s, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_pts, pts_l, pts_r, K1, D1, K2, D2, img_size,
        criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
    baseline = float(np.linalg.norm(T))
    print(f"RMS stereo      : {rms_s:.4f} px")
    print(f"Baseline |T|    : {baseline:.3f} cm")

    # ---- rektifikasi
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, img_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=C.RECTIFY_ALPHA)

    # ---- bukti rektifikasi: selisih baris (y) titik yang sama kiri vs kanan
    dy_before, dy_after = [], []
    for c_l, c_r in zip(pts_l, pts_r):
        dy_before.append(np.abs(c_l.reshape(-1, 2)[:, 1] - c_r.reshape(-1, 2)[:, 1]))
        u_l = cv2.undistortPoints(c_l, K1, D1, R=R1, P=P1).reshape(-1, 2)
        u_r = cv2.undistortPoints(c_r, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy_after.append(np.abs(u_l[:, 1] - u_r[:, 1]))
    dy_before = np.concatenate(dy_before)
    dy_after = np.concatenate(dy_after)
    print(f"|dy| sebelum rektifikasi: rata2 {dy_before.mean():.2f} px, maks {dy_before.max():.2f} px")
    print(f"|dy| sesudah rektifikasi: rata2 {dy_after.mean():.3f} px, maks {dy_after.max():.3f} px")

    # ---- cek kewajaran
    warnings = []
    angle = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
    if T[0, 0] > 0:
        warnings.append("T_x positif: kamera kiri/kanan kemungkinan tertukar (tukar LEFT_CAM/RIGHT_CAM).")
    if angle > 5:
        warnings.append(f"Sudut rotasi antar webcam {angle:.1f} derajat. Untuk dua webcam ini bisa nyata "
                        "(webcam tidak sejajar), tapi sebaiknya < 5 derajat: pasang ulang webcam agar "
                        "menghadap lurus ke depan dan sejajar, lalu kalibrasi ulang.")
    if abs(T[1, 0]) > 0.1 * abs(T[0, 0]) or abs(T[2, 0]) > 0.1 * abs(T[0, 0]):
        warnings.append("Komponen T_y/T_z > 10% T_x: webcam tidak sejajar (beda tinggi atau maju-mundur). "
                        "Samakan tinggi dan posisi depan kedua webcam.")
    zoom = P1[0, 0] / K1[0, 0]
    if zoom > 1.25:
        warnings.append(f"Fokus setelah rektifikasi {zoom:.2f}x fokus asli (gambar ter-zoom, sudut pandang "
                        "menyempit). Penyebab: webcam tidak sejajar atau R/T/distorsi tidak akurat.")
    if np.any(np.abs(D1) > 2) or np.any(np.abs(D2) > 2):
        warnings.append("Koefisien distorsi sangat besar (|k| > 2): kemungkinan overfitting.")
    if rms_s > 1.0:
        warnings.append(f"RMS stereo {rms_s:.2f} px > 1 px: kalibrasi kurang akurat.")
    if C.EXPECTED_BASELINE_CM:
        diff = abs(baseline - C.EXPECTED_BASELINE_CM) / C.EXPECTED_BASELINE_CM * 100
        if diff > 5:
            warnings.append(f"Baseline {baseline:.2f} cm beda {diff:.1f}% dari ukuran penggaris "
                            f"{C.EXPECTED_BASELINE_CM} cm. Cek SQUARE_SIZE_CM.")
    for w in warnings:
        print("PERINGATAN:", w)

    # ---- simpan
    ensure_dir(os.path.dirname(args.out))
    fs = cv2.FileStorage(args.out, cv2.FILE_STORAGE_WRITE)
    for name, val in [("mtx_left", K1), ("dist_left", D1), ("mtx_right", K2), ("dist_right", D2),
                      ("R", R), ("T", T), ("E", E), ("F", F), ("R1", R1), ("R2", R2),
                      ("P1", P1), ("P2", P2), ("Q", Q)]:
        fs.write(name, val)
    fs.write("image_size", np.array([[img_size[0]], [img_size[1]]], dtype=np.float64))
    fs.write("roi_left", np.array(roi1, dtype=np.float64).reshape(4, 1))
    fs.write("roi_right", np.array(roi2, dtype=np.float64).reshape(4, 1))
    fs.write("rms_left", float(rms_l))
    fs.write("rms_right", float(rms_r))
    fs.write("rms_stereo", float(rms_s))
    fs.write("baseline_cm", baseline)
    fs.write("square_size_cm", float(C.SQUARE_SIZE_CM))
    fs.write("n_pairs", int(len(used)))
    fs.release()
    print(f"Kalibrasi disimpan: {args.out}")

    f_rect = P1[0, 0]
    b_rect = -P2[0, 3] / P2[0, 0]
    lines = [
        "# Laporan Kalibrasi Stereo", "",
        f"- Ukuran gambar: {img_size[0]} x {img_size[1]} px",
        f"- Chessboard: {C.PATTERN_SIZE[0]} x {C.PATTERN_SIZE[1]} sudut dalam, kotak {C.SQUARE_SIZE_CM} cm",
        f"- Pasangan dipakai: {len(used)} (dibuang karena outlier: {len(removed)})", "",
        "| Besaran | Nilai |", "|---|---|",
        f"| RMS reproyeksi kamera kiri | {rms_l:.4f} px |",
        f"| RMS reproyeksi kamera kanan | {rms_r:.4f} px |",
        f"| RMS kalibrasi stereo | {rms_s:.4f} px |",
        f"| Baseline \\|T\\| | {baseline:.3f} cm |",
        f"| Sudut rotasi antar kamera | {angle:.3f} derajat |",
        f"| Fokus setelah rektifikasi f | {f_rect:.2f} px |",
        f"| Baseline setelah rektifikasi B | {b_rect:.3f} cm |",
        f"| f x B (Z = f*B/d) | {f_rect * b_rect:.1f} px*cm |",
        f"| \\|dy\\| rata-rata sebelum rektifikasi | {dy_before.mean():.2f} px |",
        f"| \\|dy\\| rata-rata sesudah rektifikasi | {dy_after.mean():.3f} px |",
        f"| \\|dy\\| maksimum sesudah rektifikasi | {dy_after.max():.3f} px |",
        "",
        "## Intrinsik kamera kiri (K1)", "```", fmt(K1), "```",
        "Distorsi kiri (k1, k2, p1, p2, k3):", "```", fmt(D1, 6), "```",
        "## Intrinsik kamera kanan (K2)", "```", fmt(K2), "```",
        "Distorsi kanan (k1, k2, p1, p2, k3):", "```", fmt(D2, 6), "```",
        "## Ekstrinsik stereo", "R (rotasi kamera kanan relatif kiri):", "```", fmt(R, 6), "```",
        "T (cm):", "```", fmt(T.ravel(), 4), "```",
        "## Matriks proyeksi setelah rektifikasi", "P1:", "```", fmt(P1), "```",
        "P2:", "```", fmt(P2), "```", "Q:", "```", fmt(Q, 6), "```",
    ]
    if warnings:
        lines += ["", "## Peringatan"] + [f"- {w}" for w in warnings]
    ensure_dir(os.path.dirname(args.report))
    with open(args.report, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Laporan disimpan: {args.report}")


if __name__ == "__main__":
    main()
