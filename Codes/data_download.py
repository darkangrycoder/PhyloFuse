"""
data_download.py
=================
Downloads, checksum-verifies, and extracts the iNaturalist 2021
train_mini + val splits from the public S3 bucket. Idempotent: safe to
re-run, skips anything already downloaded/extracted.

Usage:
    python data_download.py
    python data_download.py --data-root /path/to/inat2021
"""
import argparse
import os
import subprocess
from pathlib import Path

from config import DATA_ROOT

FILES = {
    "train_mini.tar.gz":      "s3://ml-inat-competition-datasets/2021/train_mini.tar.gz",
    "train_mini.json.tar.gz": "s3://ml-inat-competition-datasets/2021/train_mini.json.tar.gz",
    "val.tar.gz":             "s3://ml-inat-competition-datasets/2021/val.tar.gz",
    "val.json.tar.gz":        "s3://ml-inat-competition-datasets/2021/val.json.tar.gz",
}

# Known-good md5 checksums for the official 2021 release.
EXPECTED_MD5 = {
    "train_mini.tar.gz":      "db6ed8330e634445efc8fec83ae81442",
    "train_mini.json.tar.gz": "395a35be3651d86dc3b0d365b8ea5f92",
    "val.tar.gz":             "f6f6e0e242e3d4c9569ba56400938afc",
    "val.json.tar.gz":        "4d761e0f6a86cc63e8f7afc91f6a8f0b",
}


def sh(cmd: str):
    print(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def configure_aws():
    sh("aws configure set default.s3.max_concurrent_requests 20")
    sh("aws configure set default.s3.multipart_chunksize 16MB")


def download(data_root: str):
    os.chdir(data_root)
    procs = []
    for fname, s3 in FILES.items():
        if os.path.exists(fname):
            print(f"  [skip] {fname}")
        else:
            print(f"  [download] {fname}")
            procs.append(subprocess.Popen(["aws", "s3", "cp", s3, ".", "--no-sign-request"]))
    for p in procs:
        p.wait()
    print("All downloads complete.")


def verify_checksums(data_root: str):
    os.chdir(data_root)
    all_ok = True
    for fname, expected in EXPECTED_MD5.items():
        got = subprocess.run(["md5sum", fname], capture_output=True, text=True).stdout.split()[0]
        ok = got == expected
        print(f"  {'OK' if ok else 'MISMATCH'}  {fname}")
        all_ok = all_ok and ok
    assert all_ok, "Checksum failure — delete the bad file and re-run download."
    print("All checksums OK.")


def extract(data_root: str):
    os.chdir(data_root)
    for archive, outfile in [("train_mini.json.tar.gz", "train_mini.json"),
                              ("val.json.tar.gz", "val.json")]:
        if os.path.exists(outfile):
            print(f"  [skip] {archive}")
        else:
            print(f"  [extract] {archive}")
            sh(f"tar -xzf {archive}")

    for archive, outdir in [("train_mini.tar.gz", "train_mini"), ("val.tar.gz", "val")]:
        if os.path.isdir(outdir):
            print(f"  [skip] {archive}")
        else:
            print(f"  [extract] {archive} — this takes a while ...")
            sh(f"tar -xzf {archive} --checkpoint=20000 --checkpoint-action=echo='%T'")

    n_tr = int(subprocess.run("find train_mini/ -name '*.jpg' | wc -l",
                               shell=True, capture_output=True, text=True).stdout.strip())
    n_va = int(subprocess.run("find val/ -name '*.jpg' | wc -l",
                               shell=True, capture_output=True, text=True).stdout.strip())
    print(f"\ntrain_mini images: {n_tr:,}  (expect 500,000)")
    print(f"val images       : {n_va:,}  (expect 100,000)")
    assert n_tr > 490_000 and n_va > 95_000, "Extraction incomplete — re-run extract()."
    print("Extraction verified.")


def main():
    parser = argparse.ArgumentParser(description="Download + extract iNaturalist 2021 data")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--skip-checksum", action="store_true",
                         help="Skip md5 verification (not recommended)")
    args = parser.parse_args()

    Path(args.data_root).mkdir(parents=True, exist_ok=True)
    configure_aws()
    download(args.data_root)
    if not args.skip_checksum:
        verify_checksums(args.data_root)
    extract(args.data_root)


if __name__ == "__main__":
    main()
