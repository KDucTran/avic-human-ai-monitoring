#!/usr/bin/env python3
"""Download raw upstream CIFAR-10H (Peterson et al., 2019) and ResNet-110/DenseNet-BC probabilities (Kerrigan et al., 2021)."""
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_cifar10h"
RAW_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "cifar10h-raw.zip": "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-raw.zip",
    "cifar10h-counts.npy": "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy",
    "resnet-110.csv": "https://raw.githubusercontent.com/GavinKerrigan/conf_matrix_and_calibration/main/cifar10h/resnet-110.csv",
    "densenet-bc-L190-k40.csv": "https://raw.githubusercontent.com/GavinKerrigan/conf_matrix_and_calibration/main/cifar10h/densenet-bc-L190-k40.csv",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AVIC-Reproducibility-Downloader/1.0)"}

for fname, url in URLS.items():
    dest = RAW_DIR / fname
    if not dest.exists():
        print(f"Downloading {fname} ...")
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    else:
        print(f"Already present: {dest}")

zip_path = RAW_DIR / "cifar10h-raw.zip"
csv_path = RAW_DIR / "cifar10h-raw.csv"
if zip_path.exists() and not csv_path.exists():
    print("Extracting cifar10h-raw.zip ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)

print(f"All raw upstream CIFAR-10H and classifier files are ready in {RAW_DIR}")
