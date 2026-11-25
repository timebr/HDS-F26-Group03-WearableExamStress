"""Download and unpack the Wearable Exam Stress dataset into <repo>/data/.

Works no matter which folder you run it from:
    python src/download_data.py
"""

import urllib.request
import zipfile
from pathlib import Path

DATA_URL = "https://physionet.org/content/wearable-exam-stress/get-zip/1.0.0/"

# Always save next to the repository root, not relative to where you run it
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ZIP_PATH = DATA_DIR / "wearable-exam-stress.zip"


def download_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        print(f"\rDownloading: {min(downloaded / total_size * 100, 100):.1f}%", end="")
    else:
        print(f"\rDownloading: {downloaded / 1e6:.1f} MB", end="")


def extract(zip_path, dest):
    print(f"\nExtracting {zip_path.name}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)


DATA_DIR.mkdir(exist_ok=True)

if not ZIP_PATH.exists():
    urllib.request.urlretrieve(DATA_URL, ZIP_PATH, reporthook=download_progress)
extract(ZIP_PATH, DATA_DIR)

# The PhysioNet zip contains another Data.zip with the student folders inside
for inner in list(DATA_DIR.rglob("*.zip")):
    if inner != ZIP_PATH:
        extract(inner, inner.parent)

s1 = next((p for p in DATA_DIR.rglob("S1") if p.is_dir()), None)
print(f"Dataset ready. Student folders are in: {s1.parent if s1 else 'NOT FOUND'}")
def download_and_extract():
    """Fetch the dataset zip (if not already downloaded) and unpack it.

    Safe to call repeatedly: skips the download if the zip is already there.
    Kept behind this function (instead of running at import time) so other
    modules, e.g. run_pipeline.py, can import this file without triggering a
    download as a side effect.
    """
    DATA_DIR.mkdir(exist_ok=True)

    if not ZIP_PATH.exists():
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH, reporthook=download_progress)
    extract(ZIP_PATH, DATA_DIR)

    # The PhysioNet zip contains another Data.zip with the student folders inside
    for inner in list(DATA_DIR.rglob("*.zip")):
        if inner != ZIP_PATH:
            extract(inner, inner.parent)

    s1 = next((p for p in DATA_DIR.rglob("S1") if p.is_dir()), None)
    print(f"Dataset ready. Student folders are in: {s1.parent if s1 else 'NOT FOUND'}")
    return s1.parent if s1 else None


if __name__ == "__main__":
    download_and_extract()
