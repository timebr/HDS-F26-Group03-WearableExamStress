import os
import zipfile
import urllib.request
from pathlib import Path

DATA_URL = "https://physionet.org/content/wearable-exam-stress/get-zip/1.0.0/"
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEST_ZIP_PATH = DATA_DIR / "Data.zip"

def download_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size

    if total_size > 0:
        percent = downloaded / total_size * 100
        print(f"\rDownloading: {percent:.1f}%", end="")

os.makedirs(DATA_DIR, exist_ok=True)

#Download zip file

urllib.request.urlretrieve(DATA_URL, DEST_ZIP_PATH,  reporthook=download_progress)

#Extract zip file
print("Extracting dataset")
with zipfile.ZipFile(DEST_ZIP_PATH, 'r') as zip_ref:
    zip_ref.extractall(DATA_DIR)
print("Dataset ready in data/ folder")

