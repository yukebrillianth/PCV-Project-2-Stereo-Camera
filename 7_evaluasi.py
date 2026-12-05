"""
LANGKAH 7 - Evaluasi: bandingkan hasil program dengan ukuran asli (manual).

Isi dulu ground_truth.json dengan hasil ukur meteran/penggaris, lalu:
  python 7_evaluasi.py
Output: tabel di terminal + hasil/evaluasi.md (siap tempel ke README).
"""
import argparse
import json
import os

import numpy as np

import config as C
from common import ensure_dir


def get(d, dotted):
    for k in dotted.split("."):
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", default=C.GROUND_TRUTH_FILE)
    ap.add_argument("--out", default=os.path.join(C.OUTPUT_DIR, "evaluasi.md"))
    args = ap.parse_args()

    with open(args.gt) as fh:
        gt = json.load(fh)
    ring_path = gt["ringkasan"]
    if not os.path.isabs(ring_path):
        ring_path = os.path.join(os.path.dirname(os.path.abspath(args.gt)), ring_path)
    if not os.path.isfile(ring_path):
        raise SystemExit(f"Ringkasan tidak ditemukan: {ring_path}\nJalankan 6_ukur.py dulu, "
                         "atau sesuaikan field \"ringkasan\" di ground_truth.json dengan nama video Anda.")
    with open(ring_path) as fh:
        ring = json.load(fh)
    if all(item.get("asli_cm") is None for item in gt["pembanding"]):
        raise SystemExit("Semua asli_cm di ground_truth.json masih null. Isi dulu dengan hasil ukur manual.")

    lines = ["| Besaran | Ukuran asli (cm) | Hasil program, median +- std (cm) | n frame | Selisih (cm) | Error (%) |",
             "|---|---|---|---|---|---|"]
    abs_err, pct_err = [], []
    for item in gt["pembanding"]:
        real = item.get("asli_cm")
        if real is None:
            continue
        try:
            s = get(ring["segmen"][item["segmen"]], item["ukuran"])
        except KeyError:
            raise SystemExit(f"Segmen/ukuran tidak ada di ringkasan: {item['segmen']} / {item['ukuran']}")
        if s["median"] is None:
            lines.append(f"| {item['nama']} | {real:.1f} | tidak terukur | 0 | - | - |")
            continue
        diff = s["median"] - real
        pct = abs(diff) / real * 100
        abs_err.append(abs(diff))
        pct_err.append(pct)
        lines.append(f"| {item['nama']} | {real:.1f} | {s['median']:.1f} +- {s['std']:.1f} | {s['n']} | "
                     f"{diff:+.1f} | {pct:.1f} |")
    if abs_err:
        lines.append("")
        lines.append(f"Rata-rata error absolut (MAE): **{np.mean(abs_err):.2f} cm**, "
                     f"rata-rata error relatif (MAPE): **{np.mean(pct_err):.2f} %**")
    text = "\n".join(lines)
    print(text)
    ensure_dir(os.path.dirname(args.out))
    with open(args.out, "w") as fh:
        fh.write("# Evaluasi\n\n" + f"Sumber: `{os.path.basename(ring_path)}`\n\n" + text + "\n")
    print(f"\nDisimpan: {args.out}")


if __name__ == "__main__":
    main()
