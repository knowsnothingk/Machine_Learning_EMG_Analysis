#!/usr/bin/env python3
"""Turn raw NinaPro DB7 / DB3 files on your SSD into a cache for Colab.

    python prepare_data.py --db7 /Volumes/SSD/DB7 --db3 /Volumes/SSD/DB3 --out ~/ssl_cache

Subject folders may be unzipped or still `.zip`. The SSD is only read. Needs numpy, scipy.

--design paper  (default) the windowing behind the paper's numbers (MKA_CNN_V0.1):
                samples with the wanted labels are concatenated per subject (E1 then E2),
                cut into 200 ms / 100 ms windows, majority label. NO filtering.
                DB7 with labels 13-29 gives 87,614 windows.
--design fixed  your '-fixed' notebooks: each repetition filtered on its own (20-450 Hz,
                50 Hz notch), 100 ms trimmed at both ends, 400 ms / 100 ms windows.

--classes 13-29 (default, what all your code uses) = E1 movements 13-17 + E2 grasps 18-29
--classes B     Exercise B, the 17 movements of E1 (what the paper's text describes)

--filter        (design paper only) apply the filtering the paper's text describes:
                sEMG 20-450 Hz + 50 Hz notch, ACC 10 Hz low-pass.

Output folders: <out>/db7, db7_B, db7_filtered, db7_fixed, ... (same for db3).
Each subject file S01.npz holds
    X (n,48,W) float16   standardised per subject; raw value = X * std + mean
    mean, std (48,)      float64
    y (n,)               0..16
    rep (n,)             repetition 1..6
    start (n,)           first sample in the recording (E2 offset past E1), 2 kHz
    pos (n,)             offset in the concatenated signal (TNC neighbourhoods)
    pure (n,)            True if the window lies inside one repetition
    feat (n,336) float32 (design paper) the DNN baseline's hand-crafted features from the
                         RAW signal: per channel RMS, MAV, 2 x MAV slope, ZC, SSC, WL
"""
import argparse
import io
import os
import re
import zipfile

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

FS = 2000
N_EMG, N_ACC = 12, 36
NAME_RE = re.compile(r"^S(\d+)_(?:E(\d)_A\d|A\d_E(\d))\.mat$", re.IGNORECASE)

SOS_EMG = butter(4, [20, 450], btype="bandpass", fs=FS, output="sos")
B_NOTCH, A_NOTCH = iirnotch(50, 30, fs=FS)
SOS_ACC = butter(4, 10, btype="lowpass", fs=FS, output="sos")


def find_files(root, exercise):
    """{subject: (kind, path, member)} for every file of one exercise under root."""
    found = {}

    def add(name, entry):
        base = os.path.basename(name)
        if base.startswith("._"):          # macOS metadata files on external drives
            return
        m = NAME_RE.match(base)
        if m and int(m.group(2) or m.group(3)) == exercise:
            sid = int(m.group(1))
            if sid not in found or entry[0] == "mat":   # unzipped file wins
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


def fit_channels(x, n, name):
    """Pad with zeros (or cut) to exactly n channels."""
    if x.shape[1] == n:
        return x
    print(f"  ! {name} has {x.shape[1]} channels, expected {n}; padding/cutting")
    out = np.zeros((len(x), n), dtype=x.dtype)
    k = min(n, x.shape[1])
    out[:, :k] = x[:, :k]
    return out


def load(entry, exercise):
    """(signal (T,48) float32, labels, repetitions) with global labels for E2."""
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
    emg = fit_channels(np.nan_to_num(mat["emg"].astype(np.float32)), N_EMG, "emg")
    acc = fit_channels(np.nan_to_num(mat["acc"].astype(np.float32)), N_ACC, "acc")
    lab = mat["restimulus"].ravel().astype(np.int16)
    rep = mat["rerepetition"].ravel().astype(np.int16)
    if len(acc) != len(emg):
        acc = resample_poly(acc, len(emg), len(acc), axis=0)[:len(emg)].astype(np.float32)
    n = min(len(emg), len(acc), len(lab), len(rep))
    lab, rep = lab[:n], rep[:n]
    if exercise == 1 and lab.max() > 17:
        raise ValueError(f"E1 labels go up to {lab.max()}; expected at most 17")
    if exercise == 2 and (lab > 0).any() and lab[lab > 0].min() <= 17:
        lab = np.where(lab > 0, lab + 17, 0)          # some releases number E2 from 1
    return np.concatenate([emg[:n], acc[:n]], axis=1), lab, rep


def filter_emg(x):
    y = sosfiltfilt(SOS_EMG, x, axis=0)
    return filtfilt(B_NOTCH, A_NOTCH, y, axis=0).astype(np.float32)


def windows_paper(recordings, first, last, use_filter):
    win, step = 400, 200
    sig, lab, rep, raw, part = [], [], [], [], []
    offset = 0
    for i, (x, l, r) in enumerate(recordings):
        if use_filter:
            x = np.concatenate([filter_emg(x[:, :N_EMG]),
                                sosfiltfilt(SOS_ACC, x[:, N_EMG:], axis=0).astype(np.float32)], axis=1)
        keep = np.flatnonzero((l >= first) & (l <= last))
        sig.append(x[keep]); lab.append(l[keep]); rep.append(r[keep])
        raw.append(keep + offset); part.append(np.full(len(keep), i))
        offset += len(l) + 100 * FS             # keep recordings far apart in time
    sig, lab, rep, raw, part = (np.concatenate(v) for v in (sig, lab, rep, raw, part))
    pos = np.arange(0, len(sig) - win + 1, step)
    y = np.array([np.bincount(lab[s:s + win] - first, minlength=last - first + 1).argmax()
                  for s in pos])
    pure = np.array([all(v[s:s + win].min() == v[s:s + win].max() for v in (lab, rep, part))
                     for s in pos])
    X = np.stack([sig[s:s + win].T for s in pos])
    return dict(X=X, y=y.astype(np.int8), rep=rep[pos + win // 2].astype(np.int8),
                start=raw[pos], pos=pos, pure=pure)


def windows_fixed(recordings, first, last):
    win, step, trim = 800, 200, 200
    X, y, reps, start = [], [], [], []
    seen = {}                       # gesture -> repetitions found so far
    offset = 0
    for x, lab, _ in recordings:
        edges = np.flatnonzero(np.diff(lab) != 0) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(lab)]):
            g = int(lab[a])
            if not first <= g <= last:
                continue
            seen[g] = seen.get(g, 0) + 1
            seg = x[a:b].copy()
            seg[:, :N_EMG] = filter_emg(seg[:, :N_EMG])
            seg = seg[trim:len(seg) - trim]
            for s in range(0, len(seg) - win + 1, step):
                X.append(seg[s:s + win].T)
                y.append(g - first)
                reps.append(seen[g])
                start.append(offset + a + trim + s)
        offset += len(lab) + 100 * FS
    if not X:
        raise ValueError("no movement windows found")
    return dict(X=np.stack(X), y=np.array(y, np.int8), rep=np.array(reps, np.int8),
                start=np.array(start, np.int64), pos=np.array(start, np.int64),
                pure=np.ones(len(y), bool))


def dnn_features(X, thr=1e-8):
    """Hand-crafted features of your DNN notebooks, computed on raw windows (n, ch, W)."""
    out = np.empty((len(X), X.shape[1] * 7), np.float32)
    seg = X.shape[-1] // 3
    for i in range(0, len(X), 256):
        x = X[i:i + 256]
        a = np.abs(x)
        mavs = np.stack([a[..., k * seg:(k + 1) * seg].mean(-1) for k in range(3)], -1)
        d = np.diff(x, axis=-1)
        zc = (((x[..., :-1] < 0) & (x[..., 1:] > 0)) | ((x[..., :-1] > 0) & (x[..., 1:] < 0))) \
            & (np.abs(d) >= thr)
        left, right = d[..., :-1], d[..., 1:]          # x[k]-x[k-1], x[k+1]-x[k]
        ssc = (((left > 0) & (right < 0)) | ((left < 0) & (right > 0))) \
            & ((np.abs(left) >= thr) | (np.abs(right) >= thr))
        per_channel = np.stack([np.sqrt((x ** 2).mean(-1)), a.mean(-1),
                                mavs[..., 1] - mavs[..., 0], mavs[..., 2] - mavs[..., 1],
                                zc.sum(-1), ssc.sum(-1), np.abs(d).sum(-1)], -1)
        out[i:i + 256] = per_channel.reshape(len(x), -1)
    return out


def compact(data):
    X = data["X"]
    mean = X.mean(axis=(0, 2), dtype=np.float64)
    std = X.std(axis=(0, 2), dtype=np.float64)
    dead = np.flatnonzero(std < 1e-12)
    std[std < 1e-12] = 1.0
    out = np.empty(X.shape, np.float16)
    for i in range(0, len(X), 256):
        z = (X[i:i + 256] - mean[None, :, None]) / std[None, :, None]
        out[i:i + 256] = np.clip(z, -6e4, 6e4)
    data.update(X=out, mean=mean, std=std)
    return data, dead


def process_subject(entries, exercises, design, classes, use_filter):
    first, last = (1, 17) if classes == "B" else (13, 29)
    recordings = [load(e, ex) for e, ex in zip(entries, exercises)]
    if design == "fixed":
        data = windows_fixed(recordings, first, last)
    else:
        data = windows_paper(recordings, first, last, use_filter)
        data["feat"] = dnn_features(data["X"])
    return compact(data)


def run(db, root, a):
    if not os.path.isdir(root):
        raise SystemExit(f"Folder does not exist: {root}\n"
                         "On macOS, external drives are under /Volumes/<drive name>/")
    exercises = [1] if a.classes == "B" else [1, 2]
    found = [find_files(root, e) for e in exercises]
    files = {s: [f[s] for f in found] for s in sorted(set.intersection(*map(set, found)))}
    if a.subjects:
        files = {s: f for s, f in files.items() if s in a.subjects}
    if not files:
        raise SystemExit(f"No S*_E{exercises}_A1.mat found under {root}. Check the path.")
    incomplete = sorted(set.union(*map(set, found)) - set(files))
    if incomplete:
        print(f"! subjects missing an exercise file, skipped: {incomplete}")
    name = db + ("_B" if a.classes == "B" else "") + ("_filtered" if a.filter else "") \
        + ("_fixed" if a.design == "fixed" else "")
    dest = os.path.join(os.path.expanduser(a.out), name)
    os.makedirs(dest, exist_ok=True)
    print(f"\n{name}: subjects {sorted(files)}")
    total, failed = 0, []
    for sid in sorted(files):
        path = os.path.join(dest, f"S{sid:02d}.npz")
        if os.path.exists(path) and not a.overwrite:
            with np.load(path) as z:
                complete = a.design == "fixed" or "feat" in z.files
                n = len(z["y"])
            if complete:
                total += n
                print(f"  S{sid}: already done")
                continue
            print(f"  S{sid}: cache from an older version, rebuilding")
        try:
            data, dead = process_subject(files[sid], exercises, a.design, a.classes, a.filter)
        except Exception as e:      # keep going; report at the end
            print(f"  S{sid}: FAILED - {e}")
            failed.append(sid)
            continue
        np.savez(path + ".tmp.npz", **data)
        os.replace(path + ".tmp.npz", path)
        total += len(data["y"])
        note = f"  (flat channels: {dead.tolist()})" if len(dead) else ""
        print(f"  S{sid}: {len(data['y'])} windows ({int(data['pure'].sum())} inside one repetition), "
              f"{len(np.unique(data['y']))}/17 classes{note}")
    print(f"{name}: {total} windows in {dest}")
    if failed:
        print(f"{name}: FAILED subjects {failed}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db7", help="folder with the DB7 subject files")
    p.add_argument("--db3", help="folder with the DB3 subject files")
    p.add_argument("--out", default="./ssl_cache", help="output folder")
    p.add_argument("--design", choices=["paper", "fixed"], default="paper")
    p.add_argument("--classes", choices=["13-29", "B"], default="13-29")
    p.add_argument("--filter", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--subjects", type=int, nargs="+", help="only these subject numbers")
    a = p.parse_args()
    if not (a.db7 or a.db3):
        p.error("give --db7 and/or --db3")
    if a.filter and a.design == "fixed":
        p.error("--filter is for --design paper; the fixed design always filters sEMG")
    for db, root in (("db7", a.db7), ("db3", a.db3)):
        if root:
            run(db, os.path.expanduser(root), a)


if __name__ == "__main__":
    main()
