"""Build the small data files MFFNet_Replication.ipynb needs from local NinaPro zips.

For each subject only S<id>_E1_A1.mat is read, and only emg, restimulus and
rerepetition are kept. The output names match what the notebook's fetch() looks
for, so copying them to MyDrive/MFFNet_Replication/data skips the download.

Usage:
    python prepare_data.py --src /path/to/NinaPro_DB --out /path/to/mffnet_data
where --src holds ninapro_db7/ and ninapro_db3/. Finished files are skipped.
"""

import argparse
import os
import tempfile
import zipfile

from scipy import io

SETS = {"db7": ("ninapro_db7/Subject_{}.zip", range(1, 23)),
        "db3": ("ninapro_db3/s{}_0.zip", range(1, 12))}
NAMES = ["emg", "restimulus", "rerepetition"]


def convert(zip_path, sid, dst):
    want = f"S{sid}_E1_A1.mat"
    with tempfile.TemporaryDirectory(dir=os.path.dirname(dst)) as tmp:
        with zipfile.ZipFile(zip_path) as z:
            member = [n for n in z.namelist()
                      if n.split("/")[-1] == want and "__MACOSX" not in n]
            if len(member) != 1:
                raise ValueError(f"{want} not found in {zip_path}")
            path = z.extract(member[0], tmp)
        keys = {k.lower(): k for k, _, _ in io.whosmat(path)}
        d = io.loadmat(path, variable_names=[keys[n] for n in NAMES])
    data = {n: d[keys[n]] for n in NAMES}
    part = dst + ".partial.mat"
    io.savemat(part, data, do_compression=True)
    os.replace(part, dst)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    failed = []
    for db, (pattern, subjects) in SETS.items():
        for sid in subjects:
            dst = os.path.join(args.out, f"{db}_S{sid}_E1.mat")
            if os.path.exists(dst):
                continue
            try:
                d = convert(os.path.join(args.src, pattern.format(sid)), sid, dst)
            except Exception as e:
                failed.append(f"{db} S{sid}: {e}")
                print(failed[-1], flush=True)
                continue
            lab = d["restimulus"].ravel()
            rep = d["rerepetition"].ravel()
            print(f"{db} S{sid}: emg={d['emg'].shape} "
                  f"movements={len(set(lab[lab > 0].tolist()))} "
                  f"reps={sorted(set(rep[rep > 0].tolist()))} "
                  f"{os.path.getsize(dst) / 1e6:.0f} MB", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} subject(s) failed")


if __name__ == "__main__":
    main()
