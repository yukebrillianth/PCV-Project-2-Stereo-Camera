"""
Konfigurasi bersama untuk semua skrip project.
Ubah nilai di file ini sesuai kamera dan chessboard yang Anda pakai.
Semua satuan panjang dalam CENTIMETER.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ kamera
# macOS: OpenCV mengurutkan kamera berdasarkan Unique ID (lihat
# `system_profiler SPCameraDataType`). Unique ID webcam USB mengikuti PORT USB,
# jadi JANGAN PINDAH PORT. Pada setup ini:
#   0 = EMEET 0x13000... (kiri), 1 = EMEET 0x14000... (kanan),
#   sisanya Iriun / OBS / FaceTime. Cek ulang: python tools/cek_kamera.py
# Linux: boleh angka index atau path /dev/v4l/by-path/...-video-index0.
LEFT_CAM = 0    # webcam kiri  (dari sudut pandang kamera)
RIGHT_CAM = 1   # webcam kanan
FRAME_W = 640
FRAME_H = 480
FPS = 30
# Dua webcam terpisah: AUTOFOCUS WAJIB MATI. Autofocus mengubah panjang fokus,
# sehingga hasil kalibrasi tidak berlaku lagi begitu webcam fokus ulang.
DISABLE_AUTOFOCUS = True
# Nilai fokus manual (None = biarkan). Skala tergantung webcam (Logitech: 0..255,
# kecil = jauh). Pakai nilai yang SAMA saat kalibrasi dan saat merekam video.
FOCUS_VALUE = None

# --------------------------------------------------------------- chessboard
# Jumlah SUDUT DALAM (kolom, baris), bukan jumlah kotak.
# Papan 9 x 7 kotak  ->  8 x 6 sudut dalam.
PATTERN_SIZE = (8, 6)
# Sisi satu kotak dalam cm. UKUR DENGAN PENGGARIS setelah dicetak,
# karena printer sering mengubah skala. Nilai ini menentukan satuan
# baseline, sehingga salah di sini = semua hasil cm ikut salah.
SQUARE_SIZE_CM = 2.5

# ------------------------------------------------------------------- path
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CALIB_FILE = os.path.join(BASE_DIR, "result", "stereo_calibration.yaml")
OBJECT_COLOR_FILE = os.path.join(BASE_DIR, "result", "warna_objek.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "hasil")
VIDEO_DIR = os.path.join(BASE_DIR, "video")
GROUND_TRUTH_FILE = os.path.join(BASE_DIR, "ground_truth.json")

# --------------------------------------------------------------- kalibrasi
FIX_K3 = True            # kunci k3 = 0 agar distorsi tidak overfitting (lensa webcam biasa)
OUTLIER_RMS_PX = 1.0     # pasangan dengan error reproyeksi > nilai ini dibuang
RECTIFY_ALPHA = 1        # 1 = pertahankan seluruh sudut pandang (ada tepi hitam), 0 = crop.
                         # Untuk dua webcam yang tidak sejajar sempurna, alpha 0 bisa memotong kaki/kepala.
EXPECTED_BASELINE_CM = 10.0   # jarak antar pusat lensa hasil ukur penggaris (untuk cek kalibrasi)

# --------------------------------------------------------------- disparity
MIN_DISTANCE_CM = 100    # jarak terdekat benda ke kamera; menentukan numDisparities
SGBM_BLOCK_SIZE = 5

# -------------------------------------------------------------- pengukuran
BACKGROUND_SECONDS = 2.0     # detik awal video yang berisi latar kosong (tanpa orang)
DEPTH_GATE_CM = 80           # piksel foreground yang jaraknya beda > ini dari subjek dibuang
MIN_PERSON_AREA_FRAC = 0.02  # luas minimum subjek (fraksi luas gambar)
MIN_OBJECT_AREA_PX = 150     # luas minimum objek (piksel)
