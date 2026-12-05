"""
Fungsi bersama: membuka kamera, memuat kalibrasi, rektifikasi,
disparity (SGBM), konversi disparity -> jarak, dan segmentasi warna.
Hanya memakai OpenCV dan NumPy (plus pustaka standar Python).
"""
import json
import os
import sys

import cv2
import numpy as np

import config as C


# ============================================================ kamera / video
def open_camera(index, width=C.FRAME_W, height=C.FRAME_H, fps=C.FPS):
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    elif sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return cap
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if C.DISABLE_AUTOFOCUS:
        if not cap.set(cv2.CAP_PROP_AUTOFOCUS, 0):
            tool = {"darwin": "EMEETLINK / uvc-util", "linux": "v4l2-ctl"}.get(sys.platform, "aplikasi webcam")
            print(f"  Info: autofocus kamera {index} tidak bisa diatur lewat OpenCV. "
                  f"Matikan dengan {tool} (lihat README) sebelum kalibrasi.")
        if C.FOCUS_VALUE is not None:
            cap.set(cv2.CAP_PROP_FOCUS, C.FOCUS_VALUE)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Kamera {index}: {w}x{h} @ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS")
    if (w, h) != (width, height):
        print(f"  PERINGATAN: kamera {index} tidak mendukung {width}x{height}.")
    return cap


def open_stereo():
    cap_l = open_camera(C.LEFT_CAM)
    cap_r = open_camera(C.RIGHT_CAM)
    if not cap_l.isOpened() or not cap_r.isOpened():
        cap_l.release()
        cap_r.release()
        sys.exit(f"Gagal membuka kamera (LEFT={C.LEFT_CAM}, RIGHT={C.RIGHT_CAM}). "
                 "Cari index yang benar dengan `python tools/cek_kamera.py` lalu ubah config.py. "
                 "(macOS: beri izin Kamera untuk aplikasi terminal di System Settings > "
                 "Privacy & Security > Camera.)")
    size_l = (int(cap_l.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_l.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    size_r = (int(cap_r.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_r.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size_l != size_r:
        cap_l.release()
        cap_r.release()
        sys.exit(f"Resolusi kedua webcam berbeda ({size_l} vs {size_r}). "
                 "Ubah FRAME_W/FRAME_H di config.py ke resolusi yang didukung keduanya.")
    return cap_l, cap_r


def read_stereo(cap_l, cap_r):
    """grab() keduanya dulu baru retrieve(), supaya selisih waktu kiri-kanan minimal.
    Dua webcam terpisah tidak tersinkron secara hardware, jadi subjek sebaiknya diam."""
    if not (cap_l.grab() and cap_r.grab()):
        return False, None, None
    ok_l, f_l = cap_l.retrieve()
    ok_r, f_r = cap_r.retrieve()
    return ok_l and ok_r, f_l, f_r


def split_sbs(frame):
    """Video disimpan side-by-side: kiri | kanan."""
    w = frame.shape[1] // 2
    return frame[:, :w], frame[:, w:2 * w]


# ================================================================ kalibrasi
def _read_mat(fs, name):
    node = fs.getNode(name)
    return None if node.empty() else node.mat()


class StereoCalib:
    """Memuat hasil kalibrasi + membuat peta rektifikasi."""

    def __init__(self, path=C.CALIB_FILE, apply_depth_correction=True):
        if not os.path.isfile(path):
            sys.exit(f"File kalibrasi tidak ditemukan: {path}\nJalankan 2_kalibrasi.py dulu.")
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        self.K1 = _read_mat(fs, "mtx_left")
        self.D1 = _read_mat(fs, "dist_left")
        self.K2 = _read_mat(fs, "mtx_right")
        self.D2 = _read_mat(fs, "dist_right")
        self.R = _read_mat(fs, "R")
        self.T = _read_mat(fs, "T")
        self.R1 = _read_mat(fs, "R1")
        self.R2 = _read_mat(fs, "R2")
        self.P1 = _read_mat(fs, "P1")
        self.P2 = _read_mat(fs, "P2")
        self.Q = _read_mat(fs, "Q")
        size = _read_mat(fs, "image_size").flatten()
        # Koreksi hasil tools/kalibrasi_jarak.py (opsional): Z = f*B'/(d + delta)
        off, beff = fs.getNode("disparity_offset_px"), fs.getNode("baseline_eff_cm")
        corr = None if off.empty() or beff.empty() else (off.real(), beff.real())   # baca sebelum release
        fs.release()

        self.size = (int(round(size[0])), int(round(size[1])))  # (w, h)
        # Parameter kamera SETELAH rektifikasi (kiri dan kanan sama)
        self.f = float(self.P1[0, 0])
        self.cx = float(self.P1[0, 2])
        self.cy = float(self.P1[1, 2])
        # P2[0,3] = -f * B  ->  B = -P2[0,3] / f   (satuan = satuan SQUARE_SIZE_CM = cm)
        self.baseline = float(-self.P2[0, 3] / self.P2[0, 0])
        self.baseline_chessboard = self.baseline
        self.disp_offset = 0.0
        self.corrected = False
        if apply_depth_correction and corr is not None:
            self.disp_offset, self.baseline = float(corr[0]), float(corr[1])
            self.corrected = True
        if 0 < self.baseline < 1.0:
            sys.exit(f"Baseline {self.baseline:.4f} terlalu kecil untuk satuan cm. File kalibrasi ini "
                     "kemungkinan dibuat dengan satuan METER (kode lama). Kalibrasi ulang dengan 2_kalibrasi.py.")
        if self.baseline <= 0:
            sys.exit("Baseline negatif: kamera kiri dan kanan tertukar. "
                     "Tukar LEFT_CAM dan RIGHT_CAM di config.py lalu kalibrasi ulang.")

        self.map_l = cv2.initUndistortRectifyMap(self.K1, self.D1, self.R1, self.P1,
                                                 self.size, cv2.CV_16SC2)
        self.map_r = cv2.initUndistortRectifyMap(self.K2, self.D2, self.R2, self.P2,
                                                 self.size, cv2.CV_16SC2)

        # Area tidak valid setelah rektifikasi (tepi hitam) + 2 px tepi gambar.
        # Dipakai untuk mendeteksi subjek/objek yang terpotong.
        ones = np.full((self.size[1], self.size[0]), 255, np.uint8)
        valid = cv2.remap(ones, self.map_l[0], self.map_l[1], cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        valid[:2, :] = 0
        valid[-2:, :] = 0
        valid[:, :2] = 0
        valid[:, -2:] = 0
        self.invalid_l = cv2.bitwise_not(valid)

    def check_frame(self, frame):
        h, w = frame.shape[:2]
        if (w, h) != self.size:
            sys.exit(f"Ukuran frame {w}x{h} berbeda dengan ukuran kalibrasi "
                     f"{self.size[0]}x{self.size[1]}. Rekam ulang dengan resolusi yang sama.")

    def rectify(self, frame_l, frame_r):
        rl = cv2.remap(frame_l, self.map_l[0], self.map_l[1], cv2.INTER_LINEAR)
        rr = cv2.remap(frame_r, self.map_r[0], self.map_r[1], cv2.INTER_LINEAR)
        return rl, rr

    # Z = f * B / d
    def depth(self, disparity):
        return self.f * self.baseline / (np.asarray(disparity, dtype=np.float64) + self.disp_offset)

    def disparity_for_depth(self, z_cm):
        return self.f * self.baseline / z_cm - self.disp_offset

    # ukuran nyata = ukuran piksel * Z / f
    def px_to_cm(self, length_px, z_cm):
        return length_px * z_cm / self.f


# ================================================================ disparity
def create_sgbm(calib, min_distance_cm=C.MIN_DISTANCE_CM, block=C.SGBM_BLOCK_SIZE):
    d_max = calib.disparity_for_depth(min_distance_cm)
    num = int(np.ceil(d_max * 1.1 / 16.0)) * 16
    num = int(np.clip(num, 16, 256))
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num,
        blockSize=block,
        P1=8 * block * block,      # citra grayscale -> 1 kanal
        P2=32 * block * block,
        disp12MaxDiff=1,           # cek konsistensi kiri-kanan
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return sgbm, num


def compute_disparity(sgbm, rect_l, rect_r):
    """Mengembalikan disparity float (piksel). Nilai 0 = tidak valid."""
    g_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    disp = sgbm.compute(g_l, g_r).astype(np.float32) / 16.0  # SGBM memakai fixed-point x16
    disp[disp <= 0] = 0.0
    return disp


def disparity_color(disp, num_disp):
    vis = np.clip(disp / float(num_disp) * 255.0, 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    vis[disp <= 0] = 0
    return vis


def median_disparity(disp, mask, erode_px=5, min_count=30):
    """Median disparity valid di dalam mask (mask dikikis agar tepi tidak ikut)."""
    m = mask
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        eroded = cv2.erode(mask, k)
        if cv2.countNonZero(eroded) >= min_count:
            m = eroded
    vals = disp[(m > 0) & (disp > 0)]
    if vals.size < min_count:
        return None
    return float(np.median(vals))


# ========================================================== segmentasi warna
def load_color(path=C.OBJECT_COLOR_FILE):
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def color_mask(bgr, color_cfg):
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    lo = np.array(color_cfg["lower"], dtype=np.uint8)
    hi = np.array(color_cfg["upper"], dtype=np.uint8)
    if lo[0] <= hi[0]:
        mask = cv2.inRange(hsv, lo, hi)
    else:  # rentang hue melingkar (misal merah: 170..10)
        mask = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8)) | \
               cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return mask


def largest_contour(mask, min_area=0):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    return c if cv2.contourArea(c) >= min_area else None


def filled_mask(shape_hw, contour):
    m = np.zeros(shape_hw, np.uint8)
    cv2.drawContours(m, [contour], -1, 255, cv2.FILLED)
    return m


def put_text(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
