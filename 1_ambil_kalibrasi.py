"""
LANGKAH 1 - Ambil pasangan gambar chessboard dari kamera kiri & kanan.

Kontrol:
  SPASI : simpan pasangan (hanya jika papan terdeteksi di KEDUA kamera)
  A     : mode otomatis on/off (simpan tiap --interval detik)
  Q/ESC : selesai

Tips: ambil 25-40 pasangan. Variasikan posisi papan (tengah, keempat
sudut, tepi gambar), jarak (dekat & jauh) dan kemiringan (miring kiri/
kanan/atas/bawah sampai +-30 derajat). Papan harus diam saat disimpan
agar tidak blur dan kiri-kanan tetap sinkron.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

import config as C
from common import open_stereo, read_stereo, put_text, ensure_dir


def next_index(folder):
    nums = []
    for p in glob.glob(os.path.join(folder, "*.png")):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.isdigit():
            nums.append(int(stem))
    return max(nums) + 1 if nums else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=C.DATASET_DIR)
    ap.add_argument("--interval", type=float, default=1.5, help="jeda mode otomatis (detik)")
    ap.add_argument("--clear", action="store_true", help="hapus dataset lama sebelum mulai")
    args = ap.parse_args()

    left_dir = ensure_dir(os.path.join(args.dataset, "left"))
    right_dir = ensure_dir(os.path.join(args.dataset, "right"))
    if args.clear:
        for d in (left_dir, right_dir):
            for p in glob.glob(os.path.join(d, "*.png")):
                os.remove(p)
    idx = next_index(left_dir)
    saved = 0

    cap_l, cap_r = open_stereo()
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    auto = False
    last_save = 0.0
    flash = 0

    while True:
        ok, f_l, f_r = read_stereo(cap_l, cap_r)
        if not ok:
            print("Gagal membaca frame.")
            break
        g_l = cv2.cvtColor(f_l, cv2.COLOR_BGR2GRAY)
        g_r = cv2.cvtColor(f_r, cv2.COLOR_BGR2GRAY)
        found_l, c_l = cv2.findChessboardCorners(g_l, C.PATTERN_SIZE, flags)
        found_r, c_r = cv2.findChessboardCorners(g_r, C.PATTERN_SIZE, flags)

        vis_l, vis_r = f_l.copy(), f_r.copy()
        if found_l:
            cv2.drawChessboardCorners(vis_l, C.PATTERN_SIZE, c_l, found_l)
        if found_r:
            cv2.drawChessboardCorners(vis_r, C.PATTERN_SIZE, c_r, found_r)
        put_text(vis_l, f"KIRI: {'OK' if found_l else 'papan tidak terdeteksi'}", (10, 25),
                 (0, 255, 0) if found_l else (0, 0, 255))
        put_text(vis_r, f"KANAN: {'OK' if found_r else 'papan tidak terdeteksi'}", (10, 25),
                 (0, 255, 0) if found_r else (0, 0, 255))
        put_text(vis_l, f"Tersimpan sesi ini: {saved}  | auto: {'ON' if auto else 'OFF'}", (10, 50))
        put_text(vis_l, "SPASI=simpan  A=auto  Q=selesai", (10, vis_l.shape[0] - 12))
        view = np.hstack((vis_l, vis_r))
        if flash > 0:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 255, 255), 8)
            flash -= 1
        cv2.imshow("Kalibrasi (kiri | kanan)", view)

        key = cv2.waitKey(1) & 0xFF
        now = time.time()
        want = key == ord(" ") or (auto and now - last_save >= args.interval)
        if want:
            if found_l and found_r:
                name = f"{idx:04d}.png"
                cv2.imwrite(os.path.join(left_dir, name), f_l)   # simpan frame MENTAH, bukan yang digambari
                cv2.imwrite(os.path.join(right_dir, name), f_r)
                print(f"Tersimpan pasangan {name}")
                idx += 1
                saved += 1
                last_save = now
                flash = 3
            elif key == ord(" "):
                print("Tidak disimpan: papan harus terdeteksi di kedua kamera.")
        if key == ord("a"):
            auto = not auto
            last_save = now
        if key in (ord("q"), 27):
            break

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()
    print(f"Selesai. {saved} pasangan baru disimpan di {args.dataset}")


if __name__ == "__main__":
    main()
