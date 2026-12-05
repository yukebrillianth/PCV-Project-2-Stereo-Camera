"""
Koreksi hubungan disparity -> jarak memakai jarak referensi dari meteran.

Hasil kalibrasi chessboard bisa menyisakan bias disparity kecil (misalnya
karena sudut antar webcam tidak terukur tepat). Pada jarak jauh disparity
kecil, sehingga bias 1-2 px sudah memberi error jarak > 10%. Model koreksi:

    Z = f * B' / (d + delta)     <=>     1/Z = a*d + b,  a = 1/(f*B'), b = delta/(f*B')

a dan b dicari dengan regresi linear dari beberapa pasangan (d, Z_meteran).

TAHAP 1 - ambil data (live):
  python tools/kalibrasi_jarak.py
  Letakkan target bertekstur (papan chessboard yang disandarkan) menghadap
  kamera di jarak 100, 150, 200, 250, 300, 350, 400 cm (ukur dengan meteran dari
  permukaan target ke kaca lensa). KLIK target di jendela, tunggu angka stabil,
  tekan S. Disparity tersimpan ke hasil/kalibrasi_jarak.csv. Q = keluar.

TAHAP 2 - hitung koreksi:
  python tools/kalibrasi_jarak.py --fit 100,150,200,250,300,350,400
  (jarak meteran sesuai URUTAN penyimpanan). Koreksi disimpan ke file kalibrasi.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from common import (StereoCalib, open_stereo, read_stereo, create_sgbm, compute_disparity,  # noqa: E402
                    disparity_color, put_text)

CSV = os.path.join(C.OUTPUT_DIR, "kalibrasi_jarak.csv")
WIN = "Kalibrasi jarak (klik target)"
R = 10   # jendela median disparity: (2R+1) x (2R+1) piksel


def capture():
    calib = StereoCalib(apply_depth_correction=False)
    # numDisparities untuk jarak dekat 80 cm (cadangan bila bias besar)
    sgbm, num = create_sgbm(calib, min_distance_cm=80)
    cap_l, cap_r = open_stereo()
    st = {"pt": None}

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and x < calib.size[0]:
            st["pt"] = (x, y)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    hist = []
    n = sum(1 for _ in open(CSV)) - 1 if os.path.isfile(CSV) else 0
    while True:
        ok, f_l, f_r = read_stereo(cap_l, cap_r)
        if not ok:
            print("Gagal membaca frame.")
            break
        rl, rr = calib.rectify(f_l, f_r)
        disp = compute_disparity(sgbm, rl, rr)
        disp[calib.invalid_l > 0] = 0
        view = np.hstack((rl, disparity_color(disp, num)))
        d_med = None
        if st["pt"]:
            x, y = st["pt"]
            win = disp[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1]
            v = win[win > 0]
            cv2.rectangle(view, (x - R, y - R), (x + R, y + R), (0, 255, 255), 2)
            if v.size > 0.3 * win.size:
                hist = (hist + [float(np.median(v))])[-30:]
                d_med = float(np.median(hist))
                spread = float(np.std(hist))
                put_text(view, f"d = {d_med:.2f} px (std {spread:.2f}, {len(hist)} frame)", (10, 30),
                         (0, 255, 0), 0.7, 2)
                put_text(view, f"Z (belum dikoreksi) = {calib.depth(d_med):.1f} cm", (10, 60), (0, 255, 255), 0.6, 2)
            else:
                hist = []
                put_text(view, "disparity tidak valid di titik ini, klik bagian lain target", (10, 30),
                         (0, 0, 255), 0.6, 2)
        else:
            put_text(view, "KLIK target pada gambar kiri", (10, 30), (0, 255, 255), 0.7, 2)
        put_text(view, f"tersimpan: {n} | S = simpan | Q = keluar (klik jendela dulu)", (10, view.shape[0] - 12))
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and d_med is not None and len(hist) >= 15:
            new = not os.path.isfile(CSV)
            with open(CSV, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["no", "waktu", "x", "y", "disparity_px", "std_px", "z_tanpa_koreksi_cm"])
                n += 1
                w.writerow([n, time.strftime("%H:%M:%S"), st["pt"][0], st["pt"][1], f"{d_med:.3f}",
                            f"{np.std(hist):.3f}", f"{calib.depth(d_med):.1f}"])
            print(f"#{n}: d = {d_med:.2f} px  (Z tanpa koreksi {calib.depth(d_med):.1f} cm)")
            hist = []   # cegah tersimpan dua kali untuk posisi yang sama
        if key in (ord("q"), 27):
            break
    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


def fit(dist_text):
    z_true = np.array([float(v) for v in dist_text.split(",")])
    with open(CSV) as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != len(z_true):
        raise SystemExit(f"Jumlah jarak ({len(z_true)}) != jumlah data tersimpan ({len(rows)}) di {CSV}.")
    d = np.array([float(r["disparity_px"]) for r in rows])
    if len(d) < 3:
        raise SystemExit("Minimal 3 jarak (disarankan 5-7, tersebar 100-400 cm).")
    calib = StereoCalib(apply_depth_correction=False)
    a, b = np.polyfit(d, 1.0 / z_true, 1)
    fb = 1.0 / a
    delta = b / a
    z_old = calib.depth(d)
    z_new = fb / (d + delta)
    print(f"Sebelum koreksi: f*B = {calib.f * calib.baseline:.1f} px*cm (B = {calib.baseline:.3f} cm), delta = 0")
    print(f"Sesudah koreksi: f*B' = {fb:.1f} px*cm (B' = {fb / calib.f:.3f} cm), delta = {delta:+.3f} px\n")
    print(f"{'meteran':>8s} {'d (px)':>8s} {'Z lama':>8s} {'err':>7s} {'Z baru':>8s} {'err':>7s}")
    for zt, dd, zo, zn in zip(z_true, d, z_old, z_new):
        print(f"{zt:8.1f} {dd:8.2f} {zo:8.1f} {(zo - zt) / zt * 100:+6.1f}% {zn:8.1f} {(zn - zt) / zt * 100:+6.1f}%")
    e_old = np.abs(z_old - z_true) / z_true * 100
    e_new = np.abs(z_new - z_true) / z_true * 100
    print(f"\nRata-rata |error| jarak: {e_old.mean():.2f}% -> {e_new.mean():.2f}%")
    # simpan ke file kalibrasi (nilai lain tidak diubah)
    fs = cv2.FileStorage(C.CALIB_FILE, cv2.FILE_STORAGE_READ)
    nodes = {}
    for name in fs.root().keys():
        node = fs.getNode(name)
        if node.isInt():
            nodes[name] = int(node.real())
        elif node.isReal():
            nodes[name] = node.real()
        elif node.isString():
            nodes[name] = node.string()
        else:
            nodes[name] = node.mat()
    fs.release()
    nodes["disparity_offset_px"] = float(delta)
    nodes["baseline_eff_cm"] = float(fb / calib.f)
    fs = cv2.FileStorage(C.CALIB_FILE, cv2.FILE_STORAGE_WRITE)
    for name, val in nodes.items():
        fs.write(name, val)
    fs.release()
    with open(os.path.join(C.OUTPUT_DIR, "kalibrasi_jarak.md"), "w") as fh:
        fh.write("# Koreksi disparity -> jarak\n\n")
        fh.write(f"Model: Z = f * B' / (d + delta), f = {calib.f:.2f} px\n\n")
        fh.write(f"- B (chessboard) = {calib.baseline:.3f} cm, B' (koreksi) = {fb / calib.f:.3f} cm\n")
        fh.write(f"- delta = {delta:+.3f} px\n\n")
        fh.write("| Meteran (cm) | d (px) | Z tanpa koreksi (cm) | Error | Z dengan koreksi (cm) | Error |\n")
        fh.write("|---|---|---|---|---|---|\n")
        for zt, dd, zo, zn in zip(z_true, d, z_old, z_new):
            fh.write(f"| {zt:.1f} | {dd:.2f} | {zo:.1f} | {(zo - zt) / zt * 100:+.1f}% | {zn:.1f} | "
                     f"{(zn - zt) / zt * 100:+.1f}% |\n")
        fh.write(f"\nRata-rata |error| jarak: {e_old.mean():.2f}% -> {e_new.mean():.2f}%\n")
    print(f"Koreksi disimpan ke {C.CALIB_FILE} dan hasil/kalibrasi_jarak.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", help="jarak meteran (cm) dipisah koma, sesuai urutan data tersimpan")
    args = ap.parse_args()
    if args.fit:
        fit(args.fit)
    else:
        capture()


if __name__ == "__main__":
    main()
