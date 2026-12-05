"""
Membuat data stereo SINTETIS untuk menguji pipeline tanpa kamera.

Rig stereo virtual (intrinsik, distorsi, R, T) diketahui pasti, lalu
dirender dengan ray-casting:
  1. Gambar chessboard (pasangan kiri/kanan) untuk kalibrasi.
  2. Video side-by-side: latar kosong -> "orang" setinggi 170 cm memegang
     kotak hijau 20 x 12 x 8 cm (pose depan lalu pose samping).
Jika pipeline benar, hasilnya harus mendekati angka-angka ini.

  python tools/buat_data_sintetis.py --out sintetis
  python 2_kalibrasi.py --dataset sintetis/dataset --out sintetis/stereo_calibration.yaml --report sintetis/laporan_kalibrasi.md
  python 6_ukur.py sintetis/video/sintetis.avi --calib sintetis/stereo_calibration.yaml \
      --color sintetis/warna_objek.json --bg-seconds 3 --segmen "depan:4-9,samping:10-14" --out-dir sintetis/hasil
  python 7_evaluasi.py --gt sintetis/ground_truth.json --out sintetis/hasil/evaluasi.md
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402

W, H = C.FRAME_W, C.FRAME_H
SS = 2  # supersampling

# ------------------------------------------------------------ rig virtual
K1 = np.array([[900.0, 0, 322.0], [0, 900.0, 236.0], [0, 0, 1]])
K2 = np.array([[905.0, 0, 318.0], [0, 903.0, 243.0], [0, 0, 1]])
D1 = np.array([-0.12, 0.15, 0.001, -0.0008, 0.0])
D2 = np.array([-0.10, 0.10, -0.0005, 0.001, 0.0])
R_LR = cv2.Rodrigues(np.array([0.010, -0.020, 0.005]))[0]   # X_kanan = R X_kiri + T
T_LR = np.array([-8.0, 0.15, 0.25])                            # cm

# ------------------------------------------------------------ adegan (cm)
CAM_HEIGHT = 100.0     # kamera 1 m di atas lantai, sumbu y ke bawah
WALL_Z = 600.0
PERSON_Z = 420.0
PERSON_HEIGHT = 170.0
OBJ = {"panjang": 20.0, "lebar": 12.0, "tebal": 8.0}
FPS = 15


def undistort_norm(u, v, K, D, iters=25):
    k1, k2, p1, p2, k3 = D
    xd = (u - K[0, 2]) / K[0, 0]
    yd = (v - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / rad
        y = (yd - dy) / rad
    return x, y


def camera_rays(K, D, R=None, T=None):
    """Asal & arah sinar tiap sub-piksel, dalam koordinat kamera kiri."""
    j, i = np.meshgrid(np.arange(W * SS), np.arange(H * SS))
    u = (j + 0.5) / SS - 0.5
    v = (i + 0.5) / SS - 0.5
    x, y = undistort_norm(u, v, K, D)
    d = np.stack([x, y, np.ones_like(x)], axis=-1)
    if R is None:
        return np.zeros(3), d
    return -R.T @ T, d @ R   # d_kiri = R^T d_kanan  (baris: d @ R)


def make_texture(seed, base_bgr, contrast=0.5, size=512):
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), np.float32)
    for s, wgt in ((3, 0.5), (9, 0.3), (25, 0.2)):
        n = rng.standard_normal((size, size)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), s / 3.0, borderType=cv2.BORDER_REFLECT)
        acc += wgt * n / (n.std() + 1e-6)
    acc = acc / (acc.std() + 1e-6)
    shade = np.clip(1 + contrast * 0.5 * acc, 0.2, 1.8)
    return np.clip(shade[..., None] * np.array(base_bgr, np.float32)[None, None], 0, 255).astype(np.float32)


TEX = {
    "wall": make_texture(1, (190, 200, 205), 0.6),
    "floor": make_texture(2, (80, 110, 140), 0.7),
    "shirt": make_texture(3, (150, 60, 50), 0.6),
    "pants": make_texture(4, (70, 50, 40), 0.6),
    "skin": make_texture(5, (120, 160, 205), 0.4),
    "object": make_texture(6, (40, 170, 40), 0.5),
    "bg": make_texture(7, (120, 120, 120), 0.6),
}


def sample(tex, s, t, px_per_cm=4.0):
    n = tex.shape[0]
    mx = np.mod(s * px_per_cm, n).astype(np.float32)
    my = np.mod(t * px_per_cm, n).astype(np.float32)
    return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def plane_z(o, d, z):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - o[2]) / d[..., 2]
    p = o + t[..., None] * d
    return t, p


def person_mask(px, py, cx):
    """Siluet sederhana di bidang z=PERSON_Z. y ke bawah, lantai di y=CAM_HEIGHT."""
    x = px - cx
    top = CAM_HEIGHT - PERSON_HEIGHT
    head = (x ** 2 + (py - (top + 11)) ** 2) <= 11 ** 2
    neck = (np.abs(x) <= 5) & (py >= top + 20) & (py <= top + 26)
    torso = (np.abs(x) <= 20) & (py >= top + 24) & (py <= top + 92)
    arms = (np.abs(x) >= 20) & (np.abs(x) <= 27) & (py >= top + 26) & (py <= top + 85)
    legs = (np.abs(x) >= 3) & (np.abs(x) <= 15) & (py > top + 92) & (py <= CAM_HEIGHT)
    upper = head | neck | torso | arms
    return upper | legs, head | neck, legs


def render_scene(o, d, person=None, obj=None):
    t_best = np.full(d.shape[:2], np.inf)
    img = np.zeros(d.shape[:2] + (3,), np.float32)

    def hit(t, valid, color):
        nonlocal t_best
        m = valid & (t > 0) & (t < t_best)
        img[m] = color[m]
        t_best = np.where(m, t, t_best)

    t, p = plane_z(o, d, WALL_Z)
    hit(t, np.ones_like(t, bool), sample(TEX["wall"], p[..., 0], p[..., 1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = (CAM_HEIGHT - o[1]) / d[..., 1]
    pf = o + tf[..., None] * d
    hit(tf, d[..., 1] > 0, sample(TEX["floor"], pf[..., 0], pf[..., 2]))
    if person is not None:
        t, p = plane_z(o, d, PERSON_Z)
        m, skin, legs = person_mask(p[..., 0], p[..., 1], person)
        col = np.where(legs[..., None], sample(TEX["pants"], p[..., 0], p[..., 1]),
                       np.where(skin[..., None], sample(TEX["skin"], p[..., 0], p[..., 1]),
                                sample(TEX["shirt"], p[..., 0], p[..., 1])))
        hit(t, m, col)
    if obj is not None:
        cx, cy, z, w, h = obj
        t, p = plane_z(o, d, z)
        m = (np.abs(p[..., 0] - cx) <= w / 2) & (np.abs(p[..., 1] - cy) <= h / 2)
        hit(t, m, sample(TEX["object"], p[..., 0], p[..., 1], 6.0))
    return img


def finish(img_ss, rng, gain=1.0):
    img = cv2.resize(img_ss, (W, H), interpolation=cv2.INTER_AREA) * gain
    img = img + rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- chessboard
def render_board(o, d, Rb, tb):
    s = C.SQUARE_SIZE_CM
    cols, rows = C.PATTERN_SIZE
    n = Rb[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((tb - o) @ n) / (d @ n)
    p = o + t[..., None] * d
    loc = (p - tb) @ Rb       # = Rb^T (p - tb)
    bx, by = loc[..., 0], loc[..., 1]
    img = sample(TEX["bg"], d[..., 0] * 300, d[..., 1] * 300).copy()
    margin = 1.5
    inside = (t > 0) & (bx >= -s - margin) & (bx <= cols * s + margin) & \
             (by >= -s - margin) & (by <= rows * s + margin)
    sq = (bx >= -s) & (bx <= cols * s) & (by >= -s) & (by <= rows * s)
    black = ((np.floor(bx / s) + np.floor(by / s)) % 2 == 0) & sq
    img[inside] = 235.0
    img[inside & black] = 25.0
    return img


def board_corners_world(Rb, tb, margin=2.0):
    s = C.SQUARE_SIZE_CM
    cols, rows = C.PATTERN_SIZE
    xs = [-s - margin, cols * s + margin]
    ys = [-s - margin, rows * s + margin]
    pts = np.array([[x, y, 0.0] for x in xs for y in ys])
    return pts @ Rb.T + tb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sintetis")
    ap.add_argument("--pairs", type=int, default=30)
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    o_l, d_l = camera_rays(K1, D1)
    o_r, d_r = camera_rays(K2, D2, R_LR, T_LR)

    # ---------------- chessboard
    for side in ("left", "right"):
        os.makedirs(os.path.join(args.out, "dataset", side), exist_ok=True)
    made = 0
    tries = 0
    while made < args.pairs and tries < 2000:
        tries += 1
        ang = np.radians([rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-15, 15)])
        Rb = cv2.Rodrigues(ang)[0]
        z = rng.uniform(45, 110)
        u0, v0 = rng.uniform(80, W - 80), rng.uniform(70, H - 70)
        center_dir = np.array([(u0 - K1[0, 2]) / K1[0, 0], (v0 - K1[1, 2]) / K1[1, 1], 1.0])
        center_board = np.array([C.PATTERN_SIZE[0] - 1, C.PATTERN_SIZE[1] - 1, 0]) * C.SQUARE_SIZE_CM / 2
        tb = center_dir * z - Rb @ center_board
        ok = True
        for K, D, R, T in ((K1, D1, np.eye(3), np.zeros(3)), (K2, D2, R_LR, T_LR)):
            pts = board_corners_world(Rb, tb)
            pr, _ = cv2.projectPoints(pts, cv2.Rodrigues(R)[0], T, K, D)
            pr = pr.reshape(-1, 2)
            if np.any(pr[:, 0] < 8) or np.any(pr[:, 0] > W - 9) or np.any(pr[:, 1] < 8) or np.any(pr[:, 1] > H - 9):
                ok = False
        if not ok:
            continue
        gain = rng.uniform(0.85, 1.1)
        il = finish(render_board(o_l, d_l, Rb, tb), rng, gain)
        ir = finish(render_board(o_r, d_r, Rb, tb), rng, gain)
        name = f"{made:04d}.png"
        cv2.imwrite(os.path.join(args.out, "dataset", "left", name), il)
        cv2.imwrite(os.path.join(args.out, "dataset", "right", name), ir)
        made += 1
    print(f"{made} pasangan chessboard dibuat")

    # ---------------- video
    os.makedirs(os.path.join(args.out, "video"), exist_ok=True)
    vpath = os.path.join(args.out, "video", "sintetis.avi")
    wr = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (2 * W, H))
    n_frames = 14 * FPS
    obj_z = PERSON_Z - 30
    for k in range(n_frames):
        t = k / FPS
        person = obj = None
        gain = 1.0
        if t >= 3.0:
            sway = 3.0 * np.sin(2 * np.pi * t / 4.0)
            person = 10.0 + sway
            h_obj = OBJ["lebar"] if t < 9.5 else OBJ["tebal"]
            obj = (person + 2.0, CAM_HEIGHT - PERSON_HEIGHT + 55.0, obj_z, OBJ["panjang"], h_obj)
            gain = 1.03   # simulasi auto-exposure berubah saat orang masuk
        il = finish(render_scene(o_l, d_l, person, obj), rng, gain)
        ir = finish(render_scene(o_r, d_r, person, obj), rng, gain)
        wr.write(np.hstack((il, ir)))
    wr.release()
    print(f"Video: {vpath} ({n_frames} frame, {FPS} FPS)")

    with open(os.path.join(args.out, "warna_objek.json"), "w") as fh:
        json.dump({"lower": [45, 120, 60], "upper": [75, 255, 255]}, fh, indent=2)
    gt = {"ringkasan": "hasil/sintetis_ringkasan.json", "pembanding": [
        {"nama": "Tinggi subjek", "asli_cm": PERSON_HEIGHT, "segmen": "depan", "ukuran": "subjek.tinggi_cm"},
        {"nama": "Jarak subjek ke kamera", "asli_cm": PERSON_Z, "segmen": "depan", "ukuran": "subjek.jarak_cm"},
        {"nama": "Objek - panjang", "asli_cm": OBJ["panjang"], "segmen": "depan", "ukuran": "objek.sisi_panjang_cm"},
        {"nama": "Objek - lebar", "asli_cm": OBJ["lebar"], "segmen": "depan", "ukuran": "objek.sisi_pendek_cm"},
        {"nama": "Objek - tebal", "asli_cm": OBJ["tebal"], "segmen": "samping", "ukuran": "objek.sisi_pendek_cm"},
        {"nama": "Jarak objek ke kamera", "asli_cm": obj_z, "segmen": "depan", "ukuran": "objek.jarak_cm"},
    ]}
    with open(os.path.join(args.out, "ground_truth.json"), "w") as fh:
        json.dump(gt, fh, indent=2)
    print("Nilai asli:", json.dumps(gt["pembanding"], indent=1))
    print(f"Baseline asli |T| = {np.linalg.norm(T_LR):.4f} cm")


if __name__ == "__main__":
    main()
