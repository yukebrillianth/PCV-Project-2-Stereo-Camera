"""
Cek kamera yang terpasang: index mana yang merupakan webcam stereo,
resolusi yang didapat, dan snapshot tiap kamera.

  python tools/cek_kamera.py

macOS / Windows : mencoba index 0..9.
Linux           : mencoba semua /dev/video* dan menampilkan alamat stabil /dev/v4l/by-path.
Snapshot disimpan di hasil/cek_kamera/.
"""
import glob
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402


def backend():
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def candidates():
    if sys.platform.startswith("linux"):
        nodes = sorted(glob.glob("/dev/video*"), key=lambda p: int(re.sub(r"\D", "", p) or 0))
        stable = {}
        for d in ("/dev/v4l/by-path", "/dev/v4l/by-id"):
            for p in sorted(glob.glob(os.path.join(d, "*"))):
                stable.setdefault(os.path.realpath(p), []).append(p)
        return [(n, os.path.basename(n), ", ".join(stable.get(n, []))) for n in nodes]
    return [(i, f"index{i}", "") for i in range(10)]


def probe(dev):
    cap = cv2.VideoCapture(dev, backend())
    if not cap.isOpened():
        return None
    default = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_H)
    frame = None
    for _ in range(20):          # beberapa frame pertama sering gelap / belum siap
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return default, frame, fps


def main():
    out_dir = os.path.join(C.OUTPUT_DIR, "cek_kamera")
    os.makedirs(out_dir, exist_ok=True)
    size = f"{C.FRAME_W}x{C.FRAME_H}"
    print(f"{'kamera':10s} {'awal':11s} {'set ' + size:12s} {'fps':>4s} {'terang':>6s}  catatan")
    found = 0
    for dev, label, note in candidates():
        r = probe(dev)
        if r is None:
            continue
        default, frame, fps = r
        first = f"{default[0]}x{default[1]}"
        if frame is None:
            print(f"{label:10s} {first:11s} {'gagal baca':12s} {fps:4.0f} {'-':>6s}  {note}")
            continue
        found += 1
        h, w = frame.shape[:2]
        bright = float(np.mean(frame))
        vis = frame.copy()
        cv2.putText(vis, f"{label}  {w}x{h}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, f"{label}.jpg"), vis)
        if (w, h) != (C.FRAME_W, C.FRAME_H):
            note += f"  <- tidak bisa {size}"
        if bright < 25:
            note += "  <- GELAP (lensa ditutup?)"
        print(f"{label:10s} {first:11s} {f'{w}x{h}':12s} {fps:4.0f} {bright:6.0f}  {note}")
    if not found:
        print("Tidak ada kamera yang bisa dibaca. macOS: beri izin Kamera untuk aplikasi terminal di "
              "System Settings > Privacy & Security > Camera, lalu buka ulang terminalnya.")
        return
    print(f"\nSnapshot: {out_dir}")
    print("Pilih dua webcam stereo (resolusi sama), lalu isi LEFT_CAM / RIGHT_CAM di config.py.")


if __name__ == "__main__":
    main()
