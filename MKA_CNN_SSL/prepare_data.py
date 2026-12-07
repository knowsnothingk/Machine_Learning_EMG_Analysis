#!/usr/bin/env python3
"""Turn raw NinaPro DB7 / DB3 files on your SSD into a small cache for Colab.

Keeps only Exercise B (the `E1` file: 17 movements), 12 sEMG + 36 ACC channels,
applies the paper's filters and cuts 200 ms windows with 100 ms stride.

    python prepare_data.py --db7 /Volumes/SSD/DB7 --db3 /Volumes/SSD/DB3 --out ~/ssl_cache

Subject folders may be unzipped or still `.zip`. The SSD is only read.
Needs: numpy, scipy.

Output: <out>/db7/S01.npz ... and <out>/db3/S01.npz ..., each with
    X     (n, 48, 400) float16   channels 0-11 sEMG, 12-47 ACC
    y     (n,)         int8      0..16  (paper's G13..G29)
    rep   (n,)         int8      repetition 1..6
    start (n,)         int64     first sample of the window in the recording (2 kHz)
X is shifted and scaled per channel only so float16 keeps its precision. The real
z-score is fitted in the notebook on training windows, which cancels this step.
"""
import argparse
import io
import os
import re
import zipfile

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

FS = 2000
WIN = 400        # 200 ms
STRIDE = 200     # 100 ms
N_EMG, N_ACC = 12, 36
N_CLASSES = 17
# DB7 and DB1-style names: S1_E1_A1.mat or S1_A1_E1.mat
NAME_RE = re.compile(r"^S(\d+)_(?:E(\d)_A\d|A\d_E(\d))\.mat$", re.IGNORECASE)

SOS_EMG = butter(4, [20, 450], btype="bandpass", fs=FS, output="sos")
B_NOTCH, A_NOTCH = iirnotch(50, 30, fs=FS)
SOS_ACC = butter(4, 10, btype="lowpass", fs=FS, output="sos")


def find_exercise_b(root):
    """{subject: (kind, path, member)} for every Exercise B (E1) file under root."""
    found = {}

    def add(name, entry):
        base = os.path.basename(name)
        if base.startswith("._"):          # macOS metadata files on external drives
            return
        m = NAME_RE.match(base)
        if m and int(m.group(2) or m.group(3)) == 1:
            sid = int(m.group(1))
            # an unzipped .mat wins over the same file inside a zip
            if sid not in found or entry[0] == "mat":
                found[sid] = entry

    for folder, _, files in os.walk(root):
        for f in files:
            path = os.path.join(folder, f)
            if f.lower().endswith(".mat"):
                add(f, ("mat", path, None))
            elif f.lower().endswith(".zip") and not f.startswith("._"):
                try:
                    with zipfile.ZipFile(path) as z:
                        for member in z.namelist():
                            add(member, ("zip", path, member))
                except zipfile.BadZipFile:
                    print(f"  ! skipped broken zip: {path}")
    return found


def load(entry):
    kind, path, member = entry
    wanted = ["emg", "acc", "restimulus", "rerepetition"]
    if kind == "mat":
        mat = loadmat(path, variable_names=wanted)
    else:
        with zipfile.ZipFile(path) as z:
            mat = loadmat(io.BytesIO(z.read(member)), variable_names=wanted)
    missing = [k for k in wanted if k not in mat]
    if missing:
        raise ValueError(f"{member or path}: missing variables {missing}")
    return mat


def fit_channels(x, n, name):
    """Pad with zeros (or cut) to exactly n channels."""
    if x.shape[1] == n:
        return x
    print(f"  ! {name} has {x.shape[1]} channels, expected {n}; padding/cutting")
    out = np.zeros((len(x), n), dtype=x.dtype)
    k = min(n, x.shape[1])
    out[:, :k] = x[:, :k]
    return out


def process(mat):
    emg = fit_channels(mat["emg"].astype(np.float64), N_EMG, "emg")
    acc = fit_channels(mat["acc"].astype(np.float64), N_ACC, "acc")
    lab = mat["restimulus"].ravel().astype(np.int16)
    rep = mat["rerepetition"].ravel().astype(np.int16)
    n = min(len(emg), len(acc), len(lab), len(rep))
    emg, acc, lab, rep = emg[:n], acc[:n], lab[:n], rep[:n]
    if lab.max() > N_CLASSES:
        raise ValueError(f"labels go up to {lab.max()}; this is not an Exercise B file")
    emg = np.nan_to_num(emg)
    acc = np.nan_to_num(acc)

    emg = sosfiltfilt(SOS_EMG, emg, axis=0)
    emg = filtfilt(B_NOTCH, A_NOTCH, emg, axis=0)
    acc = sosfiltfilt(SOS_ACC, acc, axis=0)
    sig = np.concatenate([emg, acc], axis=1).astype(np.float32)

    # Contiguous segments of constant (movement, repetition); rest is dropped.
    edges = np.flatnonzero((np.diff(lab) != 0) | (np.diff(rep) != 0)) + 1
    bounds = np.r_[0, edges, n]
    starts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if lab[a] > 0 and rep[a] > 0:
            starts.extend(range(a, b - WIN + 1, STRIDE))
    if not starts:
        raise ValueError("no movement windows found")
    starts = np.asarray(starts, dtype=np.int64)

    X = np.stack([sig[s:s + WIN].T for s in starts])
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True)
    dead = np.flatnonzero(std.ravel() < 1e-12)
    std[std < 1e-12] = 1.0
    X = np.clip((X - mean) / std, -6e4, 6e4).astype(np.float16)
    return dict(X=X,
                y=(lab[starts] - 1).astype(np.int8),
                rep=rep[starts].astype(np.int8),
                start=starts), dead


def run(name, root, out, overwrite):
    files = find_exercise_b(root)
    if not files:
        raise SystemExit(f"No S*_E1_A1.mat found under {root}. Check the path.")
    print(f"\n{name}: subjects {sorted(files)}")
    dest = os.path.join(out, name)
    os.makedirs(dest, exist_ok=True)
    total, failed = 0, []
    for sid in sorted(files):
        path = os.path.join(dest, f"S{sid:02d}.npz")
        if os.path.exists(path) and not overwrite:
            with np.load(path) as z:
                total += len(z["y"])
            print(f"  S{sid}: already done")
            continue
        try:
            data, dead = process(load(files[sid]))
        except Exception as e:      # keep going; report at the end
            print(f"  S{sid}: FAILED - {e}")
            failed.append(sid)
            continue
        np.savez(path + ".tmp.npz", **data)
        os.replace(path + ".tmp.npz", path)
        total += len(data["y"])
        note = f"  (flat channels: {dead.tolist()})" if len(dead) else ""
        print(f"  S{sid}: {len(data['y'])} windows, "
              f"{len(np.unique(data['y']))}/{N_CLASSES} classes{note}")
    print(f"{name}: {total} windows in {dest}")
    if failed:
        print(f"{name}: FAILED subjects {failed}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db7", help="folder with the DB7 subject files")
    p.add_argument("--db3", help="folder with the DB3 subject files")
    p.add_argument("--out", default="./ssl_cache", help="output folder")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if not (a.db7 or a.db3):
        p.error("give --db7 and/or --db3")
    for name, root in (("db7", a.db7), ("db3", a.db3)):
        if root:
            run(name, os.path.expanduser(root), os.path.expanduser(a.out), a.overwrite)


if __name__ == "__main__":
    main()
