"""
add_labels_to_csv.py — makes every recording CSV self-contained: adds the columns
    label, session, rep
to each row, using the .json only once. After this, the .json is no longer needed to know
where each repetition starts.

    rep = 0          rest (before the first cue, between repetitions, at the end)
    rep = 1 .. 10    the 3-s window of repetition k (starts at the cue = the "GO")

  python add_labels_to_csv.py dataset dataset_labelled

The original files are not modified; labelled copies are written to the output folder with the
same sub-folders and names (the .json is copied too).
"""
import csv
import json
import shutil
import sys
from pathlib import Path


def label_recording(js, src_root, dst_root):
    meta = json.loads(js.read_text())
    csv_in = js.with_suffix(".csv")
    out_dir = dst_root / js.parent.relative_to(src_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_in) as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    seq_col = header.index("seq")
    g_len = int(round(meta["protocol"]["gesture_s"] * meta["fs_hz"]))
    seqs = [int(r[seq_col]) for r in data]
    rep = [0] * len(data)
    for k, cue in enumerate(meta["cue_seq"], start=1):
        # first row at or after the cue (robust to a lost frame)
        start = next((i for i, s in enumerate(seqs) if s >= cue), None)
        if start is None:
            continue
        for i in range(start, min(start + g_len, len(data))):
            rep[i] = k
    with open(out_dir / csv_in.name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header + ["label", "session", "rep"])
        for r, k in zip(data, rep):
            w.writerow(r + [meta["label"], meta["session"], k])
    shutil.copy2(js, out_dir / js.name)
    return meta["label"], meta["session"], max(rep)


def main(src, dst):
    src, dst = Path(src), Path(dst)
    n = 0
    for js in sorted(src.rglob("*.json")):
        lab, ses, reps = label_recording(js, src, dst)
        print(f"  {ses} {lab:9s} -> {reps} repetitions marked")
        n += 1
    print(f"{n} recordings written to {dst}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dataset", sys.argv[2] if len(sys.argv) > 2 else "dataset_labelled")
