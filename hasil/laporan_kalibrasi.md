# Laporan Kalibrasi Stereo

- Ukuran gambar: 640 x 480 px
- Chessboard: 8 x 6 sudut dalam, kotak 2.5 cm
- Pasangan dipakai: 32 (dibuang karena outlier: 7)

| Besaran | Nilai |
|---|---|
| RMS reproyeksi kamera kiri | 0.4207 px |
| RMS reproyeksi kamera kanan | 0.4893 px |
| RMS kalibrasi stereo | 0.6231 px |
| Baseline \|T\| | 10.357 cm |
| Sudut rotasi antar kamera | 2.399 derajat |
| Fokus setelah rektifikasi f | 400.66 px |
| Baseline setelah rektifikasi B | 10.357 cm |
| f x B (Z = f*B/d) | 4149.8 px*cm |
| \|dy\| rata-rata sebelum rektifikasi | 4.01 px |
| \|dy\| rata-rata sesudah rektifikasi | 0.328 px |
| \|dy\| maksimum sesudah rektifikasi | 2.474 px |

## Intrinsik kamera kiri (K1)
```
[[478.7587   0.     324.4541]
 [  0.     477.7342 263.7812]
 [  0.       0.       1.    ]]
```
Distorsi kiri (k1, k2, p1, p2, k3):
```
[[ 0.044052 -0.065532  0.018113  0.002814  0.      ]]
```
## Intrinsik kamera kanan (K2)
```
[[471.0103   0.     311.1334]
 [  0.     470.9415 267.7347]
 [  0.       0.       1.    ]]
```
Distorsi kanan (k1, k2, p1, p2, k3):
```
[[ 0.020403 -0.033811  0.018342 -0.006885  0.      ]]
```
## Ekstrinsik stereo
R (rotasi kamera kanan relatif kiri):
```
[[ 0.999178  0.039512  0.009109]
 [-0.039415  0.999167 -0.010575]
 [-0.009519  0.010208  0.999903]]
```
T (cm):
```
[-10.2721   0.1858  -1.3118]
```
## Matriks proyeksi setelah rektifikasi
P1:
```
[[400.6627   0.     223.4284   0.    ]
 [  0.     400.6627 278.6177   0.    ]
 [  0.       0.       1.       0.    ]]
```
P2:
```
[[  400.6627     0.       223.4284 -4149.7581]
 [    0.       400.6627   278.6177     0.    ]
 [    0.         0.         1.         0.    ]]
```
Q:
```
[[   1.          0.          0.       -223.428421]
 [   0.          1.          0.       -278.617708]
 [   0.          0.          0.        400.662725]
 [   0.          0.          0.096551   -0.      ]]
```

## Peringatan
- Komponen T_y/T_z > 10% T_x: webcam tidak sejajar (beda tinggi atau maju-mundur). Samakan tinggi dan posisi depan kedua webcam.
