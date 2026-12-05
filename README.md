# Project 2 - Pengukuran Subjek dan Objek dengan Stereo Camera

> Mata Kuliah : Pengolahan Citra dan Video <br>
> Nama : Yuke Brilliant Hestiavin <br>
> NRP : 5024241016 <br>
> Dosen : Ir. Arta Kusuma Hernanda S.T.,M.T.

Program ini mengukur **tinggi badan** orang di dalam video dan **dimensi objek** yang dipegangnya, dalam centimeter, dari video stereo camera yang dikalibrasi sendiri memakai chessboard. Program hanya memakai **OpenCV dan NumPy** (ditambah modul bawaan Python: `json`, `csv`, `argparse`, `os`, `glob`, `time`).

> **Video rekaman (input, kiri | kanan):** [`video/rekaman.mp4`](video/rekaman.mp4) (file asli untuk program: `video/rekaman_20261205_214747.avi`)
>
> **Video hasil program (gambar terektifikasi + ukuran | peta disparity):** [`hasil/rekaman_hasil.mp4`](hasil/rekaman_hasil.mp4)
>
> **Ringkasan hasil:** tinggi subjek 182.4 cm (asli 171 cm, error 6.6%), kardus 22.3 x 21.9 x 12.5 cm (asli 22 x 21 x 12 cm, error 1.2-4.5%). MAPE seluruh pengukuran **4.25%**.

---

## Daftar Isi
1. [Struktur repository](#1-struktur-repository)
2. [Alat dan persiapan](#2-alat-dan-persiapan)
3. [Cara menjalankan](#3-cara-menjalankan)
4. [Dasar teori dan metode](#4-dasar-teori-dan-metode)
5. [Hasil](#5-hasil)
6. [Evaluasi](#6-evaluasi)
7. [Pembahasan](#7-pembahasan)
8. [Uji pipeline dengan data sintetis](#8-uji-pipeline-dengan-data-sintetis)
9. [Kesimpulan](#9-kesimpulan)

---

## 1. Struktur repository

| File | Fungsi |
|---|---|
| `config.py` | Semua parameter: index kamera, resolusi, ukuran chessboard, path, parameter pengukuran |
| `common.py` | Fungsi bersama: buka kamera, muat kalibrasi, rektifikasi, SGBM, `Z = f*B/d`, segmentasi warna |
| `1_ambil_kalibrasi.py` | Ambil pasangan gambar chessboard kiri/kanan |
| `2_kalibrasi.py` | Kalibrasi tiap kamera, kalibrasi stereo, rektifikasi, lalu simpan `result/stereo_calibration.yaml` |
| `3_cek_rektifikasi.py` | Bukti rektifikasi: selisih baris titik yang sama sebelum dan sesudah, beserta gambarnya |
| `4_rekam_video.py` | Rekam video stereo side-by-side (kiri \| kanan) |
| `5_pilih_warna.py` | Pilih rentang warna HSV objek dengan klik pada video |
| `6_ukur.py` | **Program utama.** Input video, output tinggi subjek, dimensi objek, jarak, dan video hasil |
| `7_evaluasi.py` | Bandingkan hasil program dengan ukuran manual (`ground_truth.json`) |
| `ukur_manual.py` | Pengukuran dengan klik 2 titik (cadangan/validasi) |
| `tools/cek_kamera.py` | Mencari index kamera: snapshot dan resolusi tiap kamera yang terpasang |
| `tools/cek_sejajar.py` | Alat bantu menyetel rig secara live (selisih tinggi dan kemiringan kiri-kanan) |
| `tools/cek_ukur_papan.py` | Validasi kalibrasi live: ukur jarak dan ukuran papan chessboard |
| `tools/kalibrasi_jarak.py` | Koreksi hubungan disparity → jarak dengan beberapa jarak referensi (bagian 4.9) |
| `tools/buat_data_sintetis.py` | Membuat data stereo sintetis untuk menguji pipeline tanpa kamera |
| `dataset/left`, `dataset/right` | Gambar chessboard untuk kalibrasi |
| `result/` | Hasil kalibrasi (`stereo_calibration.yaml`) dan warna objek (`warna_objek.json`) |
| `video/` | Video rekaman |
| `hasil/` | Semua output: laporan kalibrasi, gambar rektifikasi, video hasil, CSV, ringkasan, evaluasi |

## 2. Alat dan persiapan

- **Kamera:** dua webcam USB **EMEET SmartCam C960 4K** yang dipasang berdampingan sebagai stereo camera (index 0 = kiri, index 1 = kanan di macOS), 640 x 480 px. Jarak antar-lensa (ukur penggaris): **10 cm**.
- **Komputer:** MacBook Air M2, Python + OpenCV 5.1 + NumPy.
- **Chessboard:** 9 x 7 kotak (8 x 6 sudut dalam), sisi kotak **2.5 cm**. Ditempel di papan yang rata dan kaku.
- **Subjek:** Rasya, tinggi asli **171 cm** (tanpa alas kaki, sama seperti di video).
- **Objek:** kardus cokelat, ukuran asli **22 x 21 x 12 cm** (muka depan 22 x 21 cm, tebal 12 cm), diukur dengan penggaris.
- **Jarak referensi untuk koreksi jarak:** meteran dan aplikasi Measure di iPhone (bagian 4.9).

### Pemasangan dua webcam (paling menentukan hasil)
Dua webcam terpisah tidak dibuat sebagai pasangan stereo, jadi pemasangannya harus diatur sendiri:
1. **Kunci posisi kedua webcam secara permanen**, misalnya dengan selotip/lem ke penggaris atau papan, atau dengan bracket di tripod. Hasil kalibrasi (R dan T) **hanya berlaku selama posisi relatif kedua webcam tidak berubah sedikit pun**. Jika webcam tersenggol, kalibrasi ulang.
2. Pasang **sejajar**: sama tinggi, sama maju-mundur, menghadap lurus ke depan (tidak saling menyerong). Jarak antar-lensa sekitar **6 sampai 12 cm**. Lebih lebar berarti jarak jauh lebih akurat, tapi area yang terlihat kedua kamera lebih sempit.
3. Sebaiknya kedua webcam **bermerek dan bertipe sama**. Jika berbeda, program tetap bisa (intrinsik dikalibrasi terpisah), tapi resolusinya harus sama.
4. **Matikan autofocus.** Autofocus mengubah panjang fokus, sehingga kalibrasi langsung tidak berlaku. `config.py` sudah mencoba mematikannya (`DISABLE_AUTOFOCUS`), tetapi di macOS OpenCV tidak bisa mengatur fokus. Cara untuk macOS ada di bagian [Catatan macOS](#catatan-macos). Di Linux, matikan lewat terminal sebelum menjalankan program. Nama kontrol berbeda tiap webcam, cek dengan `-l`:
   ```bash
   v4l2-ctl -d /dev/video2 -l
   ```
   ```bash
   v4l2-ctl -d /dev/video2 -c focus_automatic_continuous=0
   ```
   (Di driver lama namanya `focus_auto=0`.) Lakukan untuk `/dev/video4` juga. Gunakan fokus yang sama saat kalibrasi dan saat merekam.
5. Usahakan auto-exposure juga sama/terkunci (opsional, misalnya `-c auto_exposure=1` lalu `exposure_time_absolute`). Program sudah mengoreksi perubahan kecerahan global, tapi kecerahan kiri-kanan yang sangat berbeda mengganggu stereo matching.
6. Kedua webcam **tidak tersinkron secara hardware**. Program mengambil frame dengan `grab()` kiri lalu kanan sebelum `retrieve()` agar selisih waktunya minimal, tapi subjek tetap harus **diam** saat diukur.
7. Jika dua webcam di satu port/hub USB gagal dibuka bersamaan (bandwidth), colok ke port USB yang berbeda. Program sudah meminta format MJPG yang hemat bandwidth.
8. **(Linux) Jika kedua webcam identik, nomor `/dev/videoX` bisa bertukar** setelah dicabut-colok atau restart. Akibatnya kiri dan kanan tertukar diam-diam dan semua ukuran menjadi kacau. Pakai alamat yang mengikuti port USB:
   ```bash
   ls -l /dev/v4l/by-path/
   ```
   Pilih entri yang berakhiran `-video-index0` (satu per webcam), lalu isi di `config.py`, misalnya `LEFT_CAM = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1:1.0-video-index0"`. Setelah itu **jangan pindah port USB**. Sebagai pengaman tambahan, `6_ukur.py` memberi peringatan jika piksel disparity valid sangat sedikit, yang merupakan tanda kiri/kanan tertukar.

### Catatan macOS
Project ini dikerjakan di MacBook (Apple Silicon) dengan dua webcam **EMEET SmartCam C960 4K**.
- **Index kamera.** Di macOS, OpenCV memberi nomor kamera berdasarkan urutan *Unique ID* (lihat `system_profiler SPCameraDataType`). Kamera virtual (OBS, Iriun) dan kamera FaceTime ikut terhitung. Unique ID webcam USB mengikuti port USB, jadi **jangan pindah port** setelah kalibrasi. Cari index yang benar dengan:
  ```bash
  python tools/cek_kamera.py
  ```
  Pada setup ini: index 0 = EMEET kiri, index 1 = EMEET kanan, index 2 = Iriun, index 3 = OBS, index 4 = FaceTime.
- **Izin kamera.** Aplikasi terminal (Terminal, iTerm, VS Code) harus diberi izin di *System Settings → Privacy & Security → Camera*.
- **Autofocus.** EMEET C960 4K memakai autofocus PDAF, jadi autofocus **wajib dimatikan** untuk kedua webcam. Caranya lewat aplikasi resmi **EMEETLINK**, untuk **masing-masing** webcam:
  1. Matikan autofocus, lalu atur fokus manual ke nilai yang **sama** di kedua webcam. Pilih nilai yang membuat papan chessboard di jarak sekitar 1 m dan orang di jarak 3.5 m sama-sama cukup tajam.
  2. Matikan fitur yang mengubah gambar secara otomatis, jika ada: auto framing / face tracking, digital zoom, HDR. Zoom harus di posisi paling lebar (1x).
  3. Jika bisa, kunci white balance (mode manual) dengan nilai yang sama di kedua webcam.

  Pengaturan ini bisa kembali ke default setelah webcam dicabut, jadi cek ulang setiap kali sebelum kalibrasi dan merekam. **Jangan ubah fokus/zoom di antara kalibrasi dan rekaman.**
- **Resolusi.** Webcam ini default 1920x1080, tetapi program meminta 640x480 dan keduanya menerima. Resolusi harus sama saat kalibrasi dan saat merekam.

### Menyetel kesejajaran rig
Sebelum kalibrasi, jalankan:
```bash
python tools/cek_sejajar.py
```
Program mencocokkan titik yang sama di kiri dan kanan lalu menampilkan selisih tinggi `dy` dan kemiringan `roll`. Setel webcam kanan pelan-pelan sampai `|dy| < 3 px` dan `|roll| < 0.5°` (angka berubah hijau), lalu kunci posisinya. Rektifikasi tetap bisa mengoreksi sisa ketidaksejajaran, tetapi semakin sejajar rig-nya, semakin sedikit gambar yang terbuang. Pengukuran awal rig ini sebelum disetel: `dy = -18 px`, `roll = -1.5°`.

### Cara memastikan mana webcam kiri
Jalankan `python 1_ambil_kalibrasi.py`, lalu **tutup lensa webcam yang ada di sebelah kiri Anda saat Anda berdiri di BELAKANG kamera** (menghadap ke arah yang sama dengan kamera). Panel **KIRI** di layar harus menjadi gelap. Jika yang gelap panel KANAN, tukar `LEFT_CAM` dan `RIGHT_CAM`.

### Rig yang dipakai
<img src="docs/rig_kamera.jpg" width="400">

Dua webcam identik dipasang pada dual-mount di atas tripod dengan waterpass. Agar rig tetap kaku antara kalibrasi dan rekaman:
- **Kunci engsel klip webcam** dengan selotip/lakban. Engsel klip monitor mudah berubah sudut jika tersentuh atau tertarik kabel.
- Kencangkan sekrup mount dan ikat kabel USB ke kaki tripod supaya tidak menarik webcam.
- Ratakan bar dengan waterpass. Kedua webcam menghadap lurus ke depan, sama tinggi, tidak saling menyerong.
- Ukur jarak antara **pusat kedua lensa** dengan penggaris, lalu isi `EXPECTED_BASELINE_CM` di `config.py` untuk pengecekan hasil kalibrasi.
- Kalibrasi dan rekaman dilakukan dalam satu sesi tanpa melepas atau memindahkan webcam dari mount. Tripod boleh dipindah utuh, asal posisi webcam di mount tidak berubah.

### Persiapan penting sebelum mulai
1. **Ukur sisi kotak chessboard dengan penggaris** lalu isi `SQUARE_SIZE_CM` di `config.py`. Printer sering mengubah skala. Nilai ini menentukan satuan baseline, jadi kalau salah, semua hasil dalam cm ikut salah dengan rasio yang sama.
2. Pastikan `LEFT_CAM`/`RIGHT_CAM` benar (webcam kiri = webcam di sebelah kiri **dari sudut pandang kamera**, yaitu di sebelah kanan Anda jika Anda berdiri di depan kamera). Jika tertukar, `2_kalibrasi.py` akan memberi peringatan `T_x positif`.
3. Objek sebaiknya **berwarna mencolok dan berbeda dari baju dan latar**, misalnya kotak hijau/biru/merah. Bentuk kotak paling mudah diukur.
4. Latar polos, terang, dan statis (dinding). Baju kontras dengan dinding. Hindari latar gelap (rambut sulit dipisahkan) dan benda yang memantul/bergerak seperti layar TV yang menyala.
5. Ruangan harus cukup panjang: subjek berdiri sekitar 3.5 sampai 4 m dari kamera agar kepala sampai kaki terlihat. Cek dulu lewat preview `4_rekam_video.py`.

## 3. Cara menjalankan

```bash
pip install -r requirements.txt
```

### Langkah 1: ambil gambar chessboard
```bash
python 1_ambil_kalibrasi.py
```
`SPASI` = simpan pasangan (hanya jika papan terdeteksi di **kedua** kamera), `A` = mode otomatis, `Q` = selesai.
Ambil **25 sampai 40 pasangan**: papan di tengah, di keempat sudut, dan di tepi gambar; dekat dan jauh; dimiringkan ke kiri/kanan/atas/bawah sampai sekitar 30 derajat. **Papan harus diam saat disimpan.**

### Langkah 2: kalibrasi
```bash
python 2_kalibrasi.py
```
Output: `result/stereo_calibration.yaml` dan `hasil/laporan_kalibrasi.md`. Kalibrasi yang baik biasanya punya RMS < 0.5 px dan tidak memunculkan peringatan. Jika ada peringatan, ambil ulang dataset yang lebih bervariasi.

### Langkah 3: bukti rektifikasi
```bash
python 3_cek_rektifikasi.py                       # memakai pasangan chessboard
python 3_cek_rektifikasi.py --video video/rekaman.avi --t 5   # memakai frame video (titik ORB)
```
Output: `hasil/rektifikasi_sebelum.png` dan `hasil/rektifikasi_sesudah.png`.

### Langkah 4: rekam video
```bash
python 4_rekam_video.py
```
`R` = mulai/berhenti merekam, `Q` = keluar. Ganti nama file hasil menjadi `video/rekaman.avi`.

**Skenario rekaman** (penting, program bergantung pada ini):
1. Rig webcam diam (tripod/meja), menghadap lurus ke depan, setinggi sekitar 1 m. **Jangan sentuh rig setelah kalibrasi.**
2. **Mulai merekam saat area masih kosong** (hanya latar) selama **minimal 3 detik**. Bagian ini dipakai untuk mempelajari latar.
3. Masuk ke frame, berdiri tegak menghadap kamera **sekitar 3.5 sampai 4 m dari kamera**, **kepala sampai kaki harus terlihat utuh**. Pegang objek di depan dada dengan **sisi terbesar menghadap kamera**. Pegang dari bawah/belakang agar tepi objek tidak tertutup tangan.
4. Diam sekitar 5 detik (segmen **depan**: panjang x lebar).
5. Putar objek 90 derajat agar sisi **tebal/tinggi** menghadap kamera, diam sekitar 5 detik (segmen **samping**).
6. Total cukup 15 sampai 25 detik.

### Langkah 5: pilih warna objek
```bash
python 5_pilih_warna.py video/rekaman.avi
```
Geser trackbar `frame`, **klik objek**, rapikan trackbar H/S/V sampai jendela `mask` hanya berisi objek, lalu tekan `S`.

### Langkah 6: ukur
```bash
python 6_ukur.py video/rekaman.avi --bg-seconds 3 --segmen "depan:5-10,samping:12-17"
```
Sesuaikan angka detik `--segmen` dengan video Anda (lihat waktu `t=` di pojok video hasil). Output:
- `hasil/rekaman_hasil.avi`: video kiri terektifikasi + anotasi | peta disparity
- `hasil/rekaman_per_frame.csv`: hasil tiap frame
- `hasil/rekaman_ringkasan.json`: median, rata-rata, dan simpangan baku per segmen
- `hasil/rekaman_contoh_frame.png`: contoh satu frame

### Langkah 7: evaluasi
Isi angka asli (`asli_cm`) di `ground_truth.json`, lalu:
```bash
python 7_evaluasi.py
```
Output: tabel di terminal dan `hasil/evaluasi.md`.

### Cadangan: ukur manual
```bash
python ukur_manual.py video/rekaman.avi
```
Klik 2 titik (misalnya ubun-ubun dan telapak kaki). `S` menyimpan gambar dan JSON ke `hasil/`.

### Menaruh video di README
GitHub tidak bisa memutar `.avi` langsung di README. Pilihan:
- Konversi ke MP4 H.264 (misalnya `ffmpeg -i hasil/rekaman_hasil.avi -vcodec libx264 -pix_fmt yuv420p -crf 28 hasil/rekaman_hasil.mp4`), lalu di GitHub buka README → Edit → **drag & drop file MP4** ke editor. GitHub akan membuat link video yang bisa diputar.
- Atau unggah ke YouTube/Google Drive dan tempel link-nya.
- Batas file di repository GitHub 100 MB per file. Rekaman 20 detik 640x480 stereo biasanya cukup kecil.

---

## 4. Dasar teori dan metode

### 4.1 Model kamera pinhole, intrinsik, ekstrinsik, distorsi
Titik 3D $P_w$ diproyeksikan ke piksel $(u, v)$:

$$
s\begin{bmatrix}u\\v\\1\end{bmatrix} = K\,[R\,|\,t]\begin{bmatrix}X_w\\Y_w\\Z_w\\1\end{bmatrix},\qquad
K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}
$$

- **Intrinsik** $K$: panjang fokus $f_x, f_y$ (piksel) dan titik pusat $c_x, c_y$.
- **Ekstrinsik** $[R|t]$: posisi dan orientasi kamera terhadap dunia (untuk kalibrasi: terhadap chessboard).
- **Distorsi lensa** (model OpenCV), dengan $x, y$ koordinat ternormalisasi dan $r^2 = x^2 + y^2$:
  - radial: $x' = x(1 + k_1 r^2 + k_2 r^4 + k_3 r^6)$
  - tangensial: $x' \mathrel{+}= 2p_1xy + p_2(r^2 + 2x^2)$, $y' \mathrel{+}= p_1(r^2 + 2y^2) + 2p_2xy$

Pada project ini $k_3$ dikunci 0 (`FIX_K3`) karena lensa webcam tidak butuh orde setinggi itu, dan $k_3$ bebas mudah *overfitting* sampai nilainya tidak masuk akal.

### 4.2 Kalibrasi kamera dengan chessboard (metode Zhang)
Sudut dalam chessboard punya koordinat 3D yang diketahui ($Z = 0$, jarak antar sudut = `SQUARE_SIZE_CM`). Sudut dideteksi di gambar (`findChessboardCorners`), diperhalus ke sub-piksel (`cornerSubPix`), lalu `calibrateCamera` mencari $K$, koefisien distorsi, dan $[R|t]$ tiap gambar yang **meminimalkan error reproyeksi** (jarak antara sudut terdeteksi dan sudut hasil proyeksi). Pasangan gambar dengan error per-gambar > `OUTLIER_RMS_PX` dibuang, lalu kalibrasi diulang.

Chessboard 8 x 6 sudut simetris 180 derajat, jadi urutan sudut di kamera kiri dan kanan bisa terbalik. `2_kalibrasi.py` menyamakan arahnya sebelum kalibrasi stereo.

### 4.3 Kalibrasi stereo dan baseline
`stereoCalibrate` (dengan intrinsik dikunci) mencari rotasi $R$ dan translasi $T$ kamera kanan relatif terhadap kamera kiri: $X_{kanan} = R\,X_{kiri} + T$. Hasil lainnya:
- **Essential matrix** $E = [T]_\times R$ dan **fundamental matrix** $F = K_2^{-T} E K_1^{-1}$, yang memenuhi $x_2^T F x_1 = 0$ (batasan epipolar).
- **Baseline** $B = \lVert T \rVert$, yaitu jarak antar pusat optik kamera. Karena koordinat chessboard dalam cm, $B$ juga dalam cm.

### 4.4 Rektifikasi
`stereoRectify` menghitung rotasi $R_1, R_2$ yang memutar kedua kamera secara virtual agar bidang gambarnya sejajar dan garis epipolarnya **horizontal**. Hasilnya, titik yang sama berada di **baris yang sama** di gambar kiri dan kanan, sehingga pencarian pasangan cukup dilakukan di sepanjang satu baris. Proyeksi baru:

$$
P_1=\begin{bmatrix}f&0&c_x&0\\0&f&c_y&0\\0&0&1&0\end{bmatrix},\quad
P_2=\begin{bmatrix}f&0&c_x&-fB\\0&f&c_y&0\\0&0&1&0\end{bmatrix}
$$

sehingga $f$ dan $B$ setelah rektifikasi dibaca langsung: $f = P_1[0,0]$, $B = -P_2[0,3]/f$. Peta piksel dibuat dengan `initUndistortRectifyMap` (sekaligus menghilangkan distorsi) lalu diterapkan dengan `remap`. Flag `CALIB_ZERO_DISPARITY` menyamakan $c_x$ kedua kamera.

Parameter `alpha` menentukan skala gambar hasil rektifikasi. `alpha = 0` memotong gambar sampai hanya piksel valid yang tersisa (tanpa tepi hitam), tapi untuk dua webcam yang tidak sejajar sempurna hal ini memperbesar (zoom) gambar dan mempersempit sudut pandang, sehingga kepala/kaki bisa terpotong. Project ini memakai **`alpha = 1`**: seluruh sudut pandang dipertahankan dan tepi hitamnya ditandai sebagai area tidak valid. Subjek atau objek yang menyentuh area tidak valid dianggap terpotong dan frame tersebut tidak dipakai untuk ukuran.

Bukti rektifikasi dihitung secara kuantitatif: untuk setiap sudut chessboard, $|y_{kiri} - y_{kanan}|$ dibandingkan sebelum dan sesudah rektifikasi.

### 4.5 Disparity dan stereo matching (SGBM)
**Disparity** $d = x_{kiri} - x_{kanan}$ (piksel) untuk titik yang sama pada baris yang sama. Program memakai **Semi-Global Block Matching** (`StereoSGBM`):
- biaya pencocokan blok `blockSize` = 5 di sepanjang baris,
- penalti kehalusan `P1` (perubahan disparity 1 piksel) dan `P2` (lompatan lebih besar) yang diagregasi dari beberapa arah,
- `uniquenessRatio`, `disp12MaxDiff` (cek konsistensi kiri-kanan), dan filter *speckle* untuk membuang hasil salah.

`numDisparities` dihitung otomatis dari jarak terdekat yang diharapkan: $d_{max} = fB/Z_{min}$. SGBM mengeluarkan disparity *fixed-point* x16, jadi dibagi 16.

### 4.6 Dari disparity ke jarak: $Z = \dfrac{f \cdot B}{d}$
Dengan segitiga sebangun pada dua kamera sejajar berjarak $B$: titik pada kedalaman $Z$ terlihat di $x_L = f X/Z$ dan $x_R = f (X - B)/Z$, sehingga $d = x_L - x_R = fB/Z$, atau $Z = fB/d$.

Konsekuensinya, error jarak membesar kuadratik terhadap jarak:
$\Delta Z \approx \dfrac{Z^2}{fB}\,\Delta d$.

Jarak subjek/objek diambil dari **median disparity** di dalam mask-nya (mask dikikis dulu supaya piksel tepi yang sering salah tidak ikut). Median kebal terhadap piksel disparity yang salah.

### 4.7 Dari ukuran piksel ke ukuran nyata
Dari model pinhole, benda sepanjang $L$ pada jarak $Z$ (sejajar bidang gambar) tampak sepanjang $l = fL/Z$ piksel, maka:

$$
L = \frac{l \cdot Z}{f} = \frac{l \cdot B}{d}
$$

Menariknya, $f$ saling meniadakan: ukuran nyata hanya bergantung pada panjang piksel, baseline, dan disparity.

### 4.8 Segmentasi subjek dan objek
- **Subjek:** model latar dipelajari dari beberapa detik pertama video (latar kosong) dengan `BackgroundSubtractorMOG2`. Sebelum dibandingkan, kecerahan tiap frame dikoreksi (gain tiap kanal = median rasio frame/latar) agar perubahan *auto-exposure* kamera tidak membuat seluruh gambar dianggap foreground. Piksel bayangan (label 127) dibuang. Mask dirapikan dengan *opening* dan *closing*, lalu diambil kontur terbesar. Piksel yang disparity-nya jelas tidak sesuai jarak subjek (beda lebih dari `DEPTH_GATE_CM`) dibuang (*depth gating*).
  **Tinggi** = (baris paling bawah - baris paling atas + 1) x Z / f. Jika kepala atau kaki menyentuh tepi gambar atau tepi hitam hasil rektifikasi, tinggi frame itu tidak dihitung (badan terpotong).
- **Objek:** segmentasi warna HSV (`inRange`) di sekitar subjek, lalu kontur terbesar dan `minAreaRect` (persegi panjang terkecil, bisa miring). Sisi panjang dan sisi pendek dikonversi ke cm dengan jarak objek sendiri. Dimensi ketiga diukur saat objek diputar (segmen "samping").
- Nilai akhir = **median** seluruh frame valid di segmen tersebut. Simpangan baku ikut dilaporkan sebagai ukuran kestabilan.

### 4.9 Koreksi disparity → jarak dengan jarak referensi
Validasi dengan papan chessboard (`tools/cek_ukur_papan.py`) menunjukkan kalibrasi chessboard sudah tepat di jarak dekat (sisi kotak di 50-60 cm terukur 2.50 cm), tetapi di jarak jauh jarak terbaca **terlalu besar**: papan di 188 cm (meteran) terbaca 202.7 cm (+7.8%). Penyebabnya, semua gambar kalibrasi diambil di jarak 50-130 cm. Dari data sedekat itu sudut kecil antar webcam (rotasi pada sumbu vertikal) tidak bisa ditentukan tepat; kesalahan sudut 0.2° saja sudah menggeser disparity sekitar 1.5 px, dan karena $\Delta Z \approx Z^2\Delta d/(fB)$, bias ini makin besar pada jarak jauh. Papan 2.5 cm terlalu kecil untuk dikalibrasi ulang dari jarak 2-3 m (sudutnya tidak terdeteksi).

Solusinya, model $Z = fB/d$ ditulis ulang dengan **offset disparity** $\delta$ dan baseline efektif $B'$:

$$
Z = \frac{f\,B'}{d + \delta}\quad\Longleftrightarrow\quad \frac{1}{Z} = \frac{1}{fB'}\,d + \frac{\delta}{fB'}
$$

Bentuk kanan linear terhadap $d$, jadi $B'$ dan $\delta$ dicari dengan regresi linear dari beberapa pasangan (disparity target, jarak referensi). Targetnya kardus/papan yang diletakkan diam pada jarak yang diukur meteran/iPhone (`tools/kalibrasi_jarak.py`). **Tinggi subjek dan ukuran objek tidak dipakai sama sekali untuk koreksi ini**, sehingga evaluasi tetap independen. $f$, rektifikasi, dan semua parameter chessboard tidak berubah.

### 4.10 Diagram alur

```
video side-by-side ─► pisah kiri/kanan ─► remap (undistort + rektifikasi)
                                              │
                ┌─────────────────────────────┼──────────────────────────┐
                ▼                             ▼                          ▼
       koreksi gain + MOG2            StereoSGBM (disparity)       HSV inRange
       ─► mask subjek                       │                    ─► mask objek
                │                            │                          │
                └──► median disparity ◄──────┴──────► median disparity ◄┘
                          │ Z = f*B/d                      │ Z = f*B/d
                          ▼                                ▼
              tinggi = h_px * Z / f            P, L = sisi_px * Z / f
```

---

## 5. Hasil

Semua angka di bagian ini diambil dari `hasil/laporan_kalibrasi.md`, `hasil/kalibrasi_jarak.md`, `hasil/rekaman_20261205_214747_ringkasan.json`, dan `hasil/evaluasi.md`.

### 5.1 Kalibrasi
Diambil 39 pasangan gambar chessboard; 7 pasangan dibuang karena error reproyeksinya > 1 px, jadi yang dipakai **32 pasangan**.

| Besaran | Nilai |
|---|---|
| RMS reproyeksi kamera kiri | 0.421 px |
| RMS reproyeksi kamera kanan | 0.489 px |
| RMS kalibrasi stereo | 0.623 px |
| Baseline \|T\| | 10.357 cm |
| Baseline hasil ukur penggaris (pembanding) | 10 cm (selisih 3.6%) |
| Rotasi antar kamera | 2.40° |
| f setelah rektifikasi | 400.66 px |

Intrinsik kiri: $f_x = 478.8$, $f_y = 477.7$, $c_x = 324.5$, $c_y = 263.8$ px. Intrinsik kanan: $f_x = 471.0$, $f_y = 470.9$, $c_x = 311.1$, $c_y = 267.7$ px. $T = [-10.27,\ 0.19,\ -1.31]$ cm. Matriks lengkap (K, distorsi, R, T, P1, P2, Q) ada di [`hasil/laporan_kalibrasi.md`](hasil/laporan_kalibrasi.md).

Program memberi satu peringatan: komponen $T_z = -1.31$ cm (lebih dari 10% $T_x$), artinya salah satu webcam sedikit lebih maju dari yang lain. Ini tetap dikoreksi oleh rektifikasi (lihat 5.2).

### 5.2 Rektifikasi
| | \|dy\| rata-rata (32 pasangan) | Contoh pasangan 0019 (48 sudut) |
|---|---|---|
| Sebelum rektifikasi | 4.01 px | 3.80 px, 0% sudut dengan \|dy\| ≤ 1 px |
| Sesudah rektifikasi | 0.33 px (maks 2.47 px) | 0.23 px, 100% sudut dengan \|dy\| ≤ 1 px |

Sebelum rektifikasi, titik yang sama (garis berwarna) tidak sejajar dengan garis horizontal hijau:
![sebelum](hasil/rektifikasi_sebelum.png)

Sesudah rektifikasi, titik yang sama berada di baris yang sama:
![sesudah](hasil/rektifikasi_sesudah.png)

### 5.3 Disparity dan jarak
Contoh frame (kiri: gambar terektifikasi + hasil ukur; kanan: peta disparity, warna lebih "panas" = lebih dekat):
![contoh](hasil/rekaman_contoh_frame.png)

**Koreksi jarak (bagian 4.9).** Hasil regresi dari 5 jarak referensi: $B' = 11.021$ cm, $\delta = +3.198$ px.

| Jarak referensi (cm) | d (px) | Z = fB/d, tanpa koreksi (cm) | Error | Z dengan koreksi (cm) | Error |
|---|---|---|---|---|---|
| 123 | 32.81 | 126.5 | +2.8% | 122.6 | -0.3% |
| 145 | 27.00 | 153.7 | +6.0% | 146.2 | +0.8% |
| 188 | 20.47 | 202.7 | +7.8% | 186.6 | -0.8% |
| 229 | 16.19 | 256.3 | +11.9% | 227.8 | -0.5% |
| 240 | 15.06 | 275.5 | +14.8% | 241.8 | +0.8% |
| **Rata-rata \|error\|** | | | **8.7%** | | **0.6%** |

Jarak di video (segmen depan):

| | Disparity median | Z tanpa koreksi | Z dengan koreksi |
|---|---|---|---|
| Subjek | 12.9 px | 322 cm | 274.7 cm |
| Objek (kardus) | 14.3 px | 291 cm | 253.1 cm |

Kardus terbaca sekitar 22 cm lebih dekat dari badan, sesuai dengan posisinya yang dipegang di depan dada.

### 5.4 Pengukuran
Video `video/rekaman_20261205_214747.avi` (40 detik, 15 fps) dibagi menjadi segmen:
```bash
python 6_ukur.py video/rekaman_20261205_214747.avi --bg-seconds 3 --segmen "depan:31.9-35.1,samping:35.5-37.6,belakang:38.5-40.3,berdiri:8.3-23.5"
```
Detik 28-31 tidak dipakai karena ada orang lain yang lewat di depan kamera.

| Besaran | Segmen | Median (cm) | Std (cm) | Jumlah frame |
|---|---|---|---|---|
| Tinggi subjek | berdiri | 182.4 | 4.1 | 228 |
| Objek: panjang | depan | 22.3 | 0.8 | 45 |
| Objek: tinggi | depan | 21.9 | 3.4 | 45 |
| Objek: tebal | samping | 12.5 | 0.6 | 24 |
| Objek: panjang | belakang | 23.1 | 1.0 | 25 |
| Objek: tinggi | belakang | 21.9 | 0.7 | 25 |

Warna kardus dipilih di HSV `H 14-20, S 85-140, V 140-230` (`result/warna_objek.json`). Rentang ini sengaja dibuat sempit karena warna kulit tangan mirip dengan kardus (H kulit sekitar 5-14).

## 6. Evaluasi

| Besaran | Ukuran asli (cm) | Hasil program, median ± std (cm) | n frame | Selisih (cm) | Error (%) |
|---|---|---|---|---|---|
| Tinggi subjek (Rasya) | 171.0 | 182.4 ± 4.1 | 228 | +11.4 | 6.6 |
| Objek - panjang (muka depan) | 22.0 | 22.3 ± 0.8 | 45 | +0.3 | 1.2 |
| Objek - tinggi (muka depan) | 21.0 | 21.9 ± 3.4 | 45 | +0.9 | 4.5 |
| Objek - tebal (samping) | 12.0 | 12.5 ± 0.6 | 24 | +0.5 | 4.1 |
| Objek - panjang (muka belakang) | 22.0 | 23.1 ± 1.0 | 25 | +1.1 | 4.9 |
| Objek - tinggi (muka belakang) | 21.0 | 21.9 ± 0.7 | 25 | +0.9 | 4.1 |

MAE **2.50 cm**, MAPE **4.25%**.

Kalau koreksi jarak tidak dipakai (murni $Z = fB/d$ dari kalibrasi chessboard), jarak subjek menjadi 322 cm dan tingginya sekitar 214 cm (error +25%). Jadi koreksi jarak adalah langkah yang paling berpengaruh pada hasil akhir.

## 7. Pembahasan

1. **Error jarak membesar kuadratik.** $\Delta Z \approx Z^2 \Delta d / (fB)$. Dengan $fB' = 4415.7$ px*cm, pada $Z = 275$ cm error disparity 0.25 px sudah menghasilkan $\Delta Z \approx 4.3$ cm (1.6%). Bias disparity sekitar 2 px yang muncul dari kalibrasi chessboard jarak dekat memberi error sekitar 15% di jarak 2.4 m, seperti terlihat di tabel 5.3. Itu sebabnya koreksi jarak di bagian 4.9 diperlukan.
2. **Semua ukuran cenderung kebesaran.** Setelah koreksi, jarak di 123-240 cm tepat ±1%, tetapi semua ukuran tetap sedikit di atas aslinya. Kemungkinan penyebabnya:
   - **Tepi mask melebar.** Blur Gaussian sebelum HSV dan operasi *closing* menambah 1-2 piksel di tiap sisi. Pada jarak 253 cm, 1 piksel = 0.63 cm, jadi untuk kardus yang lebarnya hanya 35 px, 2 px tambahan sudah sekitar 4-5%. Ini cocok dengan error kardus (+1 sampai +5%).
   - **Ujung jari kaki.** Batas bawah subjek adalah piksel paling bawah, yaitu ujung jari kaki. Karena kamera lebih tinggi dari lantai dan jari kaki lebih maju dari tumit, ujung jari tampak beberapa piksel lebih rendah dari titik tumit. Dari gambar, selisihnya sekitar 5-8 px, atau 3-5 cm.
   - **Kamera agak menunduk.** Rig dimiringkan sedikit ke bawah supaya kaki tidak terpotong. Untuk benda tegak, kemiringan kamera $\theta$ membuat tinggi terhitung kira-kira $1/\cos\theta$ kali tinggi asli (misalnya 3.5% pada 15°). Kemiringan ini belum diukur, jadi belum dikoreksi.
   - **Rambut** menambah sekitar 1-2 cm di atas ubun-ubun.
3. **Segmentasi subjek.** Mask MOG2 sempat menyatu dengan kursi di sebelah subjek. Ini diatasi dengan hanya memakai kolom "inti" badan (kolom yang tingginya ≥ 50% kolom tertinggi), karena kepala dan kaki pasti ada di kolom itu. Pada rekaman pertama kaki subjek menempel di tepi bawah gambar, sehingga hampir semua frame ditandai terpotong; rekaman diulang dengan rig sedikit menunduk.
4. **Segmentasi objek.** Warna kulit tangan mirip warna kardus. Dengan rentang HSV awal yang lebar, tangan ikut masuk dan panjang kardus melompat-lompat antara 23 dan 28 cm. Setelah rentang dipersempit, panjangnya stabil di 22.3 cm (std 0.8 cm). Muka samping kardus lebih gelap karena bayangan, jadi pada segmen samping hanya tebal (12 cm) yang dipakai; panjang 21 cm sudah terukur dari muka depan.
5. **Kualitas kalibrasi.** RMS 0.42-0.62 px dan baseline 10.36 cm vs 10 cm penggaris (3.6%) sudah cukup baik. Kelemahannya, semua pose papan ada di jarak 50-130 cm. Untuk percobaan berikutnya, papan sebaiknya lebih besar (kotak ≥ 5 cm) supaya bisa dikalibrasi juga di jarak 2-3 m.
6. **Sinkronisasi dan gerakan.** Dua webcam tidak di-*trigger* bersamaan, jadi subjek harus diam per segmen. Frame saat ada orang lain lewat dibuang dari segmen.
7. **Rig dua webcam.** Peringatan $T_z = -1.31$ cm dan rotasi 2.4° menunjukkan rig tidak sejajar sempurna. Rektifikasi tetap berhasil (|dy| 0.33 px), tetapi gambar hasil rektifikasi jadi agak miring dan ada tepi hitam (karena `alpha = 1`).

## 8. Uji pipeline dengan data sintetis

Untuk memastikan kodenya benar secara independen dari kamera, `tools/buat_data_sintetis.py` merender rig stereo virtual dengan parameter yang diketahui memakai *ray casting*. Rig ini menghasilkan 30 pasangan chessboard dan video berisi "orang" setinggi 170 cm yang memegang kotak hijau 20 x 12 x 8 cm pada jarak 4.2 m. Video disimpan dalam MJPG, diberi noise, dan kecerahannya diubah saat orang masuk (meniru *auto-exposure*).

```bash
python tools/buat_data_sintetis.py --out sintetis
python 2_kalibrasi.py --dataset sintetis/dataset --out sintetis/stereo_calibration.yaml --report sintetis/laporan_kalibrasi.md
python 6_ukur.py sintetis/video/sintetis.avi --calib sintetis/stereo_calibration.yaml --color sintetis/warna_objek.json --bg-seconds 3 --segmen "depan:4-9,samping:10-14" --out-dir sintetis/hasil
python 7_evaluasi.py --gt sintetis/ground_truth.json --out sintetis/hasil/evaluasi.md
```

Dua skenario diuji (OpenCV 4.14 dan 5.1 memberi angka yang sama):
- **A. Dua webcam identik, hampir sejajar:** f = 900 px, rotasi antar kamera 1.3 derajat, baseline 8.005 cm (nilai bawaan skrip).
- **B. Dua webcam berbeda dan agak menyerong:** f kiri 900 px, f kanan 760 px, distorsi berbeda, rotasi antar kamera 4.1 derajat, baseline 10.02 cm, dengan selisih tinggi dan maju-mundur antar webcam.

| Kalibrasi | A: asli | A: hasil | B: asli | B: hasil |
|---|---|---|---|---|
| Baseline | 8.005 cm | 8.003 cm | 10.020 cm | 10.013 cm |
| RMS stereo | | 0.107 px | | 0.108 px |
| \|dy\| rata-rata sebelum rektifikasi | | 0.49 px | | 11.85 px |
| \|dy\| rata-rata sesudah rektifikasi | 0 | 0.081 px | 0 | 0.058 px |

| Besaran | Asli (cm) | A: program (cm) | A: error | B: program (cm) | B: error |
|---|---|---|---|---|---|
| Tinggi subjek | 170.0 | 169.4 | 0.4% | 169.0 | 0.6% |
| Jarak subjek | 420.0 | 419.2 | 0.2% | 417.5 | 0.6% |
| Objek: panjang | 20.0 | 20.0 | 0.1% | 20.0 | 0.2% |
| Objek: lebar | 12.0 | 12.1 | 0.9% | 12.4 | 3.1% |
| Objek: tebal | 8.0 | 8.3 | 3.4% | 8.4 | 5.0% |
| Jarak objek | 390.0 | 391.8 | 0.5% | 391.4 | 0.4% |
| **Rata-rata error relatif** | | | **0.90%** | | **1.63%** |

Pada skenario B dengan `alpha = 0`, gambar hasil rektifikasi ter-zoom 1.16x sehingga kaki terpotong dan tinggi tidak bisa diukur. Ini alasan project memakai `alpha = 1`. Pada data nyata error biasanya lebih besar karena faktor-faktor di bagian 7.

## 9. Kesimpulan
1. Kalibrasi tiap kamera dan kalibrasi stereo dengan chessboard 8 x 6 (kotak 2.5 cm) berhasil dengan RMS stereo 0.62 px dan baseline 10.36 cm (penggaris: 10 cm).
2. Rektifikasi menurunkan selisih baris titik yang sama dari 4.01 px menjadi 0.33 px, jadi titik yang sama sudah berada di baris yang sama.
3. Disparity dihitung dengan StereoSGBM dan diubah ke jarak dengan $Z = fB/d$. Kalibrasi chessboard jarak dekat menyisakan bias disparity sekitar 1.5-3 px yang membuat jarak 2.4 m terbaca 15% terlalu jauh. Dengan koreksi $Z = fB'/(d+\delta)$ dari 5 jarak referensi, error jarak turun menjadi 0.6%.
4. Tinggi subjek terukur 182.4 cm (asli 171 cm, error 6.6%). Dimensi kardus terukur 22.3 x 21.9 x 12.5 cm (asli 22 x 21 x 12 cm, error 1.2-4.9%). Rata-rata error seluruh pengukuran 4.25%.
5. Faktor yang paling berpengaruh adalah bias disparity pada jarak jauh. Setelah itu dikoreksi, error yang tersisa terutama berasal dari batas segmentasi (tepi mask, ujung jari kaki) dan kemiringan kamera.
