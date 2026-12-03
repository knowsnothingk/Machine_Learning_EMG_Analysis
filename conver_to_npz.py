"""
NinaPro DB7 -> per-subject .npz (windowed EMG)

Finds every S<subject>_E<exercise>_A1.mat file anywhere under --root
(any folder depth, any letter case), filters, windows and saves:
    <out>/s<id>.npz  with  X: (N, 12, win) float32, y: (N,), rep: (N,)

Usage:
    python conver_to_npz.py                       # search current folder
    python conver_to_npz.py --root ./ninapro_db7  # search a specific folder
    python conver_to_npz.py --subjects 1 2 3      # only some subjects
"""

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt

FS = 2000
B, A = butter(4, [20 / (FS / 2), 450 / (FS / 2)], btype="band")
FILE_RE = re.compile(r"S(\d+)_E(\d)_A1\.mat$", re.IGNORECASE)
E2_OFFSET = 17  # Exercise 1 has 17 movements


def find_files(root):
    """Return {subject_id: {exercise: path}} for every DB7 .mat under root."""
    files = defaultdict(dict)
    for path in glob.glob(os.path.join(root, "**", "*.mat"), recursive=True):
        m = FILE_RE.search(os.path.basename(path))
        if m:
            files[int(m.group(1))][int(m.group(2))] = path
    return files


def fill_rest_reps(reps):
    """Rest samples (rep 0) inherit the repetition of the movement before them."""
    idx = np.where(reps > 0, np.arange(len(reps)), 0)
    np.maximum.accumulate(idx, out=idx)
    return reps[idx]


def window(emg, labels, reps, win, step):
    X, Y, R = [], [], []
    for s in range(0, len(emg) - win + 1, step):
        lab = labels[s:s + win]
        if lab[0] == lab[-1] and (lab == lab[0]).all():
            X.append(emg[s:s + win].T)
            Y.append(lab[0])
            R.append(reps[s + win // 2])
    if not X:
        return (np.empty((0, emg.shape[1], win), np.float32),
                np.empty(0, np.int64), np.empty(0, np.int64))
    return np.stack(X).astype(np.float32), np.array(Y), np.array(R)


def process_subject(sid, ex_paths, win, step):
    Xs, Ys, Rs = [], [], []
    for ex in sorted(ex_paths):
        mat = sio.loadmat(ex_paths[ex])
        emg = filtfilt(B, A, mat["emg"].astype(np.float64), axis=0).astype(np.float32)
        labels = mat["restimulus"].ravel().astype(np.int64)
        reps = fill_rest_reps(mat["rerepetition"].ravel().astype(np.int64))

        # Shift E2 labels only if they start at 1 (not already numbered 18..40)
        if ex == 2 and (labels > 0).any() and labels[labels > 0].min() == 1:
            labels = np.where(labels > 0, labels + E2_OFFSET, 0)

        X, Y, R = window(emg, labels, reps, win, step)  # window per exercise
        print(f"  E{ex}: {os.path.basename(ex_paths[ex])}  emg={emg.shape}  windows={len(X)}")
        Xs.append(X); Ys.append(Y); Rs.append(R)

    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Rs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".", help="folder containing the DB7 .mat files")
    p.add_argument("--out", default="./db7_npz", help="output folder")
    p.add_argument("--subjects", type=int, nargs="*", help="subject ids (default: all found)")
    p.add_argument("--win", type=int, default=400, help="window length in samples (400 = 200 ms)")
    p.add_argument("--step", type=int, default=100, help="window stride in samples (100 = 50 ms)")
    args = p.parse_args()

    files = find_files(args.root)
    if not files:
        raise SystemExit(
            f"No S*_E*_A1.mat files found under '{os.path.abspath(args.root)}'.\n"
            "Did you unzip the subject archives? Try:  find . -name '*.mat' | head")

    print(f"Found subjects: {sorted(files)}")
    os.makedirs(args.out, exist_ok=True)

    for sid in sorted(args.subjects or files):
        if sid not in files:
            print(f"S{sid}: not found, skipping")
            continue
        if len(files[sid]) < 2:
            print(f"S{sid}: warning, only exercise(s) {sorted(files[sid])} found")
        print(f"S{sid}:")
        X, y, rep = process_subject(sid, files[sid], args.win, args.step)
        out_path = os.path.join(args.out, f"s{sid}.npz")
        np.savez(out_path, X=X, y=y, rep=rep)
        print(f"  saved {out_path}  X={X.shape}  classes={len(np.unique(y))}  "
              f"reps={np.unique(rep).tolist()}")


if __name__ == "__main__":
    main()
