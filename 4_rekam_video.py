"""
LANGKAH 4 - Rekam video stereo (side-by-side: kiri | kanan) dalam satu file.

Kontrol:
  R     : mulai / berhenti merekam
  Q/ESC : keluar

Skenario rekaman yang disarankan (lihat README):
  1. Mulai rekam saat area masih KOSONG (latar saja) +-3 detik.
  2. Masuk ke frame, berdiri tegak 3.5-4 m dari kamera, seluruh badan
     (kepala sampai kaki) terlihat. Pegang objek di depan dada,
     menghadap kamera, jangan menutupi tepi objek dengan tangan.
  3. Diam +-5 detik, lalu putar objek 90 derajat untuk memperlihatkan
     sisi lainnya, diam lagi +-5 detik.
Frame yang disimpan adalah frame MENTAH (belum direktifikasi).
"""
import argparse
import os
import time

import cv2
import numpy as np

import config as C
from common import open_stereo, read_stereo, put_text, ensure_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=C.VIDEO_DIR)
    args = ap.parse_args()
    ensure_dir(args.out_dir)

    cap_l, cap_r = open_stereo()
    writer = None
    path = None
    n_rec = 0
    t_rec = 0.0
    fps_est = None
    t_prev = time.time()

    while True:
        ok, f_l, f_r = read_stereo(cap_l, cap_r)
        if not ok:
            print("Gagal membaca frame.")
            break
        if f_l.shape != f_r.shape:
            raise SystemExit("Resolusi kamera kiri dan kanan berbeda.")
        now = time.time()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps_est = 1.0 / dt if fps_est is None else 0.9 * fps_est + 0.1 / dt

        sbs = np.hstack((f_l, f_r))
        if writer is not None:
            writer.write(sbs)
            n_rec += 1

        vis = sbs.copy()
        h, w = f_l.shape[:2]
        for x in (w // 2, w + w // 2):  # garis bantu tengah
            cv2.line(vis, (x, 0), (x, h - 1), (0, 255, 255), 1)
        status = f"REKAM {n_rec / max(fps_est or 1, 1):.1f}s" if writer else "siap (R = rekam)"
        put_text(vis, f"{status} | {fps_est or 0:.1f} FPS", (10, 25),
                 (0, 0, 255) if writer else (0, 255, 0), 0.65, 2)
        put_text(vis, "Kepala & kaki harus terlihat utuh", (10, h - 12))
        cv2.imshow("Rekam stereo (kiri | kanan)", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            if writer is None:
                fps = float(min(max(round(fps_est or C.FPS), 1), C.FPS))  # batasi ke FPS kamera
                path = os.path.join(args.out_dir, time.strftime("rekaman_%Y%m%d_%H%M%S.avi"))
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (2 * w, h))
                if not writer.isOpened():
                    raise SystemExit("VideoWriter gagal dibuka.")
                n_rec = 0
                t_rec = now
                print(f"Mulai merekam {path} @ {fps:.0f} FPS")
            else:
                writer.release()
                writer = None
                print(f"Selesai: {path} ({n_rec} frame, {now - t_rec:.1f} s)")
        if key in (ord("q"), 27):
            break

    if writer is not None:
        writer.release()
        print(f"Selesai: {path} ({n_rec} frame)")
    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
