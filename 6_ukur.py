"""
LANGKAH 6 - Ukur tinggi subjek dan dimensi objek dari VIDEO stereo.

Alur per frame:
  frame side-by-side -> pisah kiri/kanan -> rektifikasi -> disparity (SGBM)
  -> segmentasi subjek (background subtraction + gerbang kedalaman)
  -> segmentasi objek (warna HSV)
  -> jarak  Z = f * B / d   (d = median disparity di dalam mask)
  -> ukuran nyata = ukuran_piksel * Z / f

Asumsi: beberapa detik pertama video (BACKGROUND_SECONDS) berisi latar kosong.

Contoh:
  python 6_ukur.py video/rekaman.avi
  python 6_ukur.py video/rekaman.avi --segmen "depan:4-9,samping:11-15"
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

import config as C
from common import (StereoCalib, split_sbs, create_sgbm, compute_disparity, disparity_color,
                    median_disparity, load_color, color_mask, largest_contour, filled_mask,
                    put_text, ensure_dir)

K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def parse_segments(text):
    if not text:
        return [("semua", 0.0, float("inf"))]
    segs = []
    for part in text.split(","):
        name, rng = part.split(":")
        a, b = rng.split("-")
        segs.append((name.strip(), float(a), float(b)))
    return segs


def compensate_gain(frame, bg_ref):
    """Koreksi perubahan kecerahan global (auto-exposure / white balance kamera).
    Gain tiap kanal = median(frame / latar); median kebal terhadap area subjek."""
    f = frame.astype(np.float32)
    sf, sb = f[::4, ::4], bg_ref[::4, ::4]
    out = np.empty_like(f)
    for c in range(3):
        v = sb[..., c] > 15
        g = float(np.median(sf[..., c][v] / sb[..., c][v])) if np.any(v) else 1.0
        out[..., c] = f[..., c] / max(g, 1e-3)
    return np.clip(out, 0, 255).astype(np.uint8)


def segment_person(fg, disp, calib, use_gate, min_area):
    """Mengembalikan (contour, mask, disparity_median) subjek atau (None, None, None)."""
    m = (fg == 255).astype(np.uint8) * 255           # 127 = bayangan (dibuang)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K_OPEN)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K_CLOSE)
    c = largest_contour(m, min_area)
    if c is None:
        return None, None, None
    mask = filled_mask(m.shape, c)
    d_p = median_disparity(disp, mask, erode_px=7)
    if d_p is None:
        return c, mask, None
    if use_gate:
        # Buang piksel foreground yang jaraknya jelas bukan jarak subjek
        # (misal dinding yang berubah terang karena auto-exposure kamera).
        z = calib.depth(d_p)
        d_hi = calib.disparity_for_depth(max(z - C.DEPTH_GATE_CM, 1.0))
        d_lo = calib.disparity_for_depth(z + C.DEPTH_GATE_CM)
        bad = (disp > 0) & ((disp < d_lo) | (disp > d_hi))
        m2 = m.copy()
        m2[bad] = 0
        m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, K_OPEN)
        m2 = cv2.morphologyEx(m2, cv2.MORPH_CLOSE, K_CLOSE)
        c2 = largest_contour(m2, min_area)
        # pakai hasil gerbang hanya jika tidak memangkas subjek secara drastis
        if c2 is not None and cv2.contourArea(c2) >= 0.6 * cv2.contourArea(c):
            mask2 = filled_mask(m.shape, c2)
            d2 = median_disparity(disp, mask2, erode_px=7)
            if d2 is not None:
                c, mask, d_p = c2, mask2, d2
    return (*core_columns(c, mask, min_area), d_p)


def core_columns(c, mask, min_area):
    """Buang benda pendek yang menempel di samping subjek (kursi, meja) yang ikut
    terdeteksi foreground: hanya kolom yang tingginya >= 50% kolom tertinggi
    (badan dari kepala ke kaki) dan bersambung dengan kolom tertinggi yang dipakai.
    Kepala dan kaki selalu ada di kolom inti, jadi tinggi badan tidak terpotong."""
    cols = np.count_nonzero(mask, axis=0)
    peak = int(np.argmax(cols))
    tall = cols >= 0.5 * cols[peak]
    x0, x1 = peak, peak
    while x0 > 0 and tall[x0 - 1]:
        x0 -= 1
    while x1 < len(tall) - 1 and tall[x1 + 1]:
        x1 += 1
    m = mask.copy()
    m[:, :x0] = 0
    m[:, x1 + 1:] = 0
    c2 = largest_contour(m, min_area)
    if c2 is None:
        return c, mask
    return c2, filled_mask(mask.shape, c2)


def segment_object(rect_l, color_cfg, person_contour, shape_hw):
    mask = color_mask(rect_l, color_cfg)
    if person_contour is not None:   # objek dipegang -> cari di sekitar subjek saja
        x, y, w, h = cv2.boundingRect(person_contour)
        roi = np.zeros(shape_hw, np.uint8)
        pad = int(0.3 * w)
        roi[max(0, y):y + h, max(0, x - pad):x + w + pad] = 255
        mask = cv2.bitwise_and(mask, roi)
    c = largest_contour(mask, C.MIN_OBJECT_AREA_PX)
    if c is None:
        return None, None
    return c, filled_mask(shape_hw, c)


def invalid_contact_rows(mask, invalid):
    """Baris-baris tempat mask bersentuhan dengan area tidak valid (tepi gambar / tepi hitam rektifikasi)."""
    hit = cv2.bitwise_and(cv2.dilate(mask, np.ones((5, 5), np.uint8)), invalid)
    return np.nonzero(hit)[0]


def stat(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"median": None, "mean": None, "std": None, "n": 0}
    return {"median": round(float(np.median(v)), 2), "mean": round(float(v.mean()), 2),
            "std": round(float(v.std()), 2), "n": int(v.size)}


def fmt(x, unit="cm"):
    return "-" if x is None else f"{x:.1f} {unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--calib", default=C.CALIB_FILE)
    ap.add_argument("--color", default=C.OBJECT_COLOR_FILE)
    ap.add_argument("--bg-seconds", type=float, default=C.BACKGROUND_SECONDS)
    ap.add_argument("--segmen", default=None, help='misal "depan:4-9,samping:11-15" (detik)')
    ap.add_argument("--no-gate", action="store_true", help="matikan gerbang kedalaman subjek")
    ap.add_argument("--show", action="store_true", help="tampilkan jendela selama proses")
    ap.add_argument("--out-dir", default=C.OUTPUT_DIR)
    args = ap.parse_args()

    calib = StereoCalib(args.calib)
    sgbm, num_disp = create_sgbm(calib)
    color_cfg = load_color(args.color)
    if color_cfg is None:
        print("PERINGATAN: file warna objek belum ada -> objek tidak diukur. Jalankan 5_pilih_warna.py.")
    segments = parse_segments(args.segmen)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or C.FPS
    W, H = calib.size
    min_person_area = C.MIN_PERSON_AREA_FRAC * W * H

    ensure_dir(args.out_dir)
    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_video = os.path.join(args.out_dir, f"{stem}_hasil.avi")
    out_csv = os.path.join(args.out_dir, f"{stem}_per_frame.csv")
    out_json = os.path.join(args.out_dir, f"{stem}_ringkasan.json")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"MJPG"), fps, (2 * W, H))

    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
    print(f"f = {calib.f:.2f} px, B = {calib.baseline:.3f} cm, koreksi disparity = {calib.disp_offset:+.3f} px, "
          f"numDisparities = {num_disp}")
    if not calib.corrected:
        print("PERINGATAN: koreksi jarak belum ada (tools/kalibrasi_jarak.py). Jarak jauh bisa bias.")
    print(f"Latar dipelajari dari {args.bg_seconds:.1f} detik pertama video.")

    rows = []
    bg_sum, bg_n, bg_ref = None, 0, None
    valid_frac = []
    snapshot_saved = False
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / fps
        raw_l, raw_r = split_sbs(frame)
        calib.check_frame(raw_l)
        rect_l, rect_r = calib.rectify(raw_l, raw_r)

        if t < args.bg_seconds:
            bg.apply(rect_l, learningRate=-1)
            bg_sum = rect_l.astype(np.float64) if bg_sum is None else bg_sum + rect_l
            bg_n += 1
            vis = rect_l.copy()
            put_text(vis, f"t={t:.1f}s  mempelajari latar...", (10, 25), (0, 255, 255))
            writer.write(np.hstack((vis, np.zeros_like(vis))))
            continue

        if bg_ref is None:
            if bg_sum is None:
                raise SystemExit("Tidak ada frame latar. Periksa --bg-seconds.")
            bg_ref = (bg_sum / bg_n).astype(np.float32)
        fg = bg.apply(compensate_gain(rect_l, bg_ref), learningRate=0)
        disp = compute_disparity(sgbm, rect_l, rect_r)
        disp[calib.invalid_l > 0] = 0   # tepi hitam hasil rektifikasi: disparity tidak bermakna
        valid_frac.append(np.count_nonzero(disp > 0) / max(np.count_nonzero(calib.invalid_l == 0), 1))
        vis = rect_l.copy()
        row = {"frame": idx, "t": round(t, 3)}

        # ---------------- subjek
        pc, pmask, d_p = segment_person(fg, disp, calib, not args.no_gate, min_person_area)
        if pc is not None:
            x, y, w, h = cv2.boundingRect(pc)
            top, bottom = y, y + h - 1
            rows_hit = invalid_contact_rows(pmask, calib.invalid_l)
            # terpotong jika kepala atau kaki menyentuh tepi area valid
            cut = bool(np.any(rows_hit <= top + 4) or np.any(rows_hit >= bottom - 4))
            z_p = calib.depth(d_p) if d_p else None
            h_px = bottom - top + 1
            h_cm = calib.px_to_cm(h_px, z_p) if (z_p and not cut) else None
            row.update(person_disp=d_p, person_z_cm=z_p, height_px=h_px, height_cm=h_cm, person_cut=cut)
            cv2.drawContours(vis, [pc], -1, (0, 255, 0), 1)
            cx = x + w // 2
            cv2.line(vis, (x, top), (x + w, top), (0, 255, 0), 2)
            cv2.line(vis, (x, bottom), (x + w, bottom), (0, 255, 0), 2)
            cv2.arrowedLine(vis, (cx, bottom), (cx, top), (0, 255, 0), 1, tipLength=0.02)
            label = "terpotong" if cut else fmt(h_cm)
            put_text(vis, f"Tinggi: {label}", (min(x + w + 5, W - 160), top + 15), (0, 255, 0))
            put_text(vis, f"Z: {fmt(z_p)}", (min(x + w + 5, W - 160), top + 35), (0, 255, 0))

        # ---------------- objek
        if color_cfg is not None:
            oc, omask = segment_object(rect_l, color_cfg, pc, (H, W))
            if oc is not None:
                d_o = median_disparity(disp, omask, erode_px=3, min_count=20)
                z_o = calib.depth(d_o) if d_o else None
                (ocx, ocy), (rw, rh), ang = cv2.minAreaRect(oc)
                long_px, short_px = max(rw, rh) + 1, min(rw, rh) + 1
                bad = invalid_contact_rows(omask, calib.invalid_l).size > 0 or z_o is None
                long_cm = None if bad else calib.px_to_cm(long_px, z_o)
                short_cm = None if bad else calib.px_to_cm(short_px, z_o)
                row.update(obj_disp=d_o, obj_z_cm=z_o, obj_long_px=long_px, obj_short_px=short_px,
                           obj_long_cm=long_cm, obj_short_cm=short_cm, obj_angle=ang)
                box = cv2.boxPoints(((ocx, ocy), (rw, rh), ang)).astype(np.int32)
                cv2.drawContours(vis, [box], -1, (255, 0, 255), 2)
                ty = int(ocy + max(rw, rh) / 2 + 18)
                tx = max(5, int(ocx - 90))
                put_text(vis, f"{fmt(long_cm)} x {fmt(short_cm)}", (tx, min(ty, H - 25)), (255, 0, 255))
                put_text(vis, f"Z: {fmt(z_o)}", (tx, min(ty + 20, H - 5)), (255, 0, 255))

        put_text(vis, f"t={t:.1f}s  f={calib.f:.0f}px  B={calib.baseline:.2f}cm", (10, 25), (0, 255, 255))
        dvis = disparity_color(disp, num_disp)
        put_text(dvis, "disparity (SGBM)", (10, 25))
        out = np.hstack((vis, dvis))
        writer.write(out)
        rows.append(row)
        if not snapshot_saved and row.get("height_cm") and row.get("obj_long_cm"):
            cv2.imwrite(os.path.join(args.out_dir, f"{stem}_contoh_frame.png"), out)
            snapshot_saved = True
        if args.show:
            cv2.imshow("hasil", out)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    vf = float(np.median(valid_frac)) if valid_frac else 0.0
    if vf < 0.15:
        print("\n" + "!" * 70)
        print(f"PERINGATAN: hanya {vf * 100:.0f}% piksel punya disparity valid (normalnya > 30%).")
        print("Kemungkinan: webcam kiri/kanan TERTUKAR saat merekam (nomor /dev/video berubah),")
        print("atau webcam bergeser setelah kalibrasi. Cek: python 3_cek_rektifikasi.py --video <video>")
        print("!" * 70 + "\n")
    if not rows:
        raise SystemExit("Tidak ada frame yang diproses (video lebih pendek dari waktu latar?).")

    # ---------------- simpan per frame
    keys = ["frame", "t", "person_disp", "person_z_cm", "height_px", "height_cm", "person_cut",
            "obj_disp", "obj_z_cm", "obj_long_px", "obj_short_px", "obj_long_cm", "obj_short_cm", "obj_angle"]
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(r[k], 3) if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

    # ---------------- ringkasan per segmen
    summary = {"video": os.path.basename(args.video),
               "kalibrasi": {"f_px": round(calib.f, 3), "baseline_cm": round(calib.baseline, 4),
                             "baseline_chessboard_cm": round(calib.baseline_chessboard, 4),
                             "disparity_offset_px": round(calib.disp_offset, 4),
                             "num_disparities": num_disp},
               "disparity_valid_median": round(vf, 3),
               "segmen": {}}
    print()
    for name, a, b in segments:
        sel = [r for r in rows if a <= r["t"] <= b]
        s = {"waktu_s": [a, None if b == float("inf") else b], "jumlah_frame": len(sel),
             "subjek": {"tinggi_cm": stat(r.get("height_cm") for r in sel),
                        "jarak_cm": stat(r.get("person_z_cm") for r in sel)},
             "objek": {"sisi_panjang_cm": stat(r.get("obj_long_cm") for r in sel),
                       "sisi_pendek_cm": stat(r.get("obj_short_cm") for r in sel),
                       "jarak_cm": stat(r.get("obj_z_cm") for r in sel if r.get("obj_long_cm"))}}
        summary["segmen"][name] = s
        print(f"== Segmen '{name}' ({len(sel)} frame)")
        for grp in ("subjek", "objek"):
            for k, v in s[grp].items():
                if v["n"]:
                    print(f"   {grp:6s} {k:16s}: median {v['median']:8.2f} cm  (std {v['std']:.2f}, n={v['n']})")
                else:
                    print(f"   {grp:6s} {k:16s}: tidak ada frame valid")
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nVideo hasil : {out_video}\nPer frame   : {out_csv}\nRingkasan   : {out_json}")


if __name__ == "__main__":
    main()
