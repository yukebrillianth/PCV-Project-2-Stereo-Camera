"""
Bantu menyetel rig dua webcam SEBELUM kalibrasi (live).

  python tools/cek_sejajar.py

Titik yang sama di kiri dan kanan dicocokkan (ORB), lalu ditampilkan:
  dy   : selisih tinggi (piksel). Negatif = gambar kanan lebih tinggi.
  roll : kemiringan gambar kanan terhadap kiri (derajat).
Putar/miringkan webcam KANAN pelan-pelan sampai |dy| < 3 px dan |roll| < 0.5 derajat.
Arahkan kamera ke ruangan yang banyak detail (bukan dinding polos).
Q / ESC = keluar.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import open_stereo, read_stereo, put_text  # noqa: E402


def measure(orb, matcher, img_l, img_r):
    g_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    k_l, d_l = orb.detectAndCompute(g_l, None)
    k_r, d_r = orb.detectAndCompute(g_r, None)
    if d_l is None or d_r is None:
        return None
    good = [p[0] for p in matcher.knnMatch(d_l, d_r, k=2)
            if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 30:
        return None
    pl = np.float32([k_l[m.queryIdx].pt for m in good])
    pr = np.float32([k_r[m.trainIdx].pt for m in good])
    # Inlier geometri epipolar (buang pasangan salah cocok)
    F, inl = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.0, 0.99)
    if F is None or inl is None or inl.sum() < 30:
        return None
    m = inl.ravel() == 1
    d_y = pr[m, 1] - pl[m, 1]
    dy = float(np.median(d_y))
    # Roll: rotasi pada sumbu optik membuat dy berubah linear terhadap x
    # (dy = x * tan(roll)). Kemiringan dicari dengan fit garis robust (2 iterasi).
    x = pl[m, 0] - img_l.shape[1] / 2.0
    keep = np.ones(len(x), bool)
    for _ in range(2):
        k, c = np.polyfit(x[keep], d_y[keep], 1)
        res = np.abs(d_y - (k * x + c))
        keep = res < max(1.5, 2.5 * np.median(res))
    roll = float(np.degrees(np.arctan(k)))
    return dy, roll, int(m.sum()), pl[m], pr[m]


def main():
    cap_l, cap_r = open_stereo()
    orb = cv2.ORB_create(2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    hist = []
    while True:
        ok, f_l, f_r = read_stereo(cap_l, cap_r)
        if not ok:
            print("Gagal membaca frame.")
            break
        res = measure(orb, matcher, f_l, f_r)
        w = f_l.shape[1]
        view = np.hstack((f_l, f_r))
        for y in range(40, view.shape[0], 40):
            cv2.line(view, (0, y), (view.shape[1] - 1, y), (0, 255, 0), 1)
        if res is None:
            put_text(view, "titik cocok kurang - arahkan ke area yang banyak detail", (10, 25), (0, 0, 255), 0.6, 2)
        else:
            dy, roll, n, pl, pr = res
            hist = (hist + [(dy, roll)])[-10:]          # rata-rata 10 frame agar angka tidak loncat
            dy_s, roll_s = np.median(np.array(hist), axis=0)
            ok_dy, ok_roll = abs(dy_s) < 3, abs(roll_s) < 0.5
            for a, b in zip(pl[::15], pr[::15]):
                cv2.line(view, (int(a[0]), int(a[1])), (int(b[0]) + w, int(b[1])), (255, 200, 0), 1)
            put_text(view, f"dy = {dy_s:+.1f} px", (10, 30), (0, 255, 0) if ok_dy else (0, 0, 255), 0.8, 2)
            put_text(view, f"roll = {roll_s:+.2f} deg", (10, 62), (0, 255, 0) if ok_roll else (0, 0, 255), 0.8, 2)
            put_text(view, f"titik cocok: {n}", (10, 90))
            if ok_dy and ok_roll:
                put_text(view, "SEJAJAR - kunci posisi webcam", (w + 10, 30), (0, 255, 0), 0.8, 2)
        put_text(view, "target: |dy| < 3 px, |roll| < 0.5 deg   Q = keluar", (10, view.shape[0] - 12))
        cv2.imshow("Setel kesejajaran (kiri | kanan)", view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
