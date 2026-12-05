# Koreksi disparity -> jarak

Model: Z = f * B' / (d + delta), f = 400.66 px

- B (chessboard) = 10.357 cm, B' (koreksi) = 11.021 cm
- delta = +3.198 px

| Meteran (cm) | d (px) | Z tanpa koreksi (cm) | Error | Z dengan koreksi (cm) | Error |
|---|---|---|---|---|---|
| 123.0 | 32.81 | 126.5 | +2.8% | 122.6 | -0.3% |
| 145.0 | 27.00 | 153.7 | +6.0% | 146.2 | +0.8% |
| 188.0 | 20.47 | 202.7 | +7.8% | 186.6 | -0.8% |
| 229.0 | 16.19 | 256.3 | +11.9% | 227.8 | -0.5% |
| 240.0 | 15.06 | 275.5 | +14.8% | 241.8 | +0.8% |

Rata-rata |error| jarak: 8.68% -> 0.64%
