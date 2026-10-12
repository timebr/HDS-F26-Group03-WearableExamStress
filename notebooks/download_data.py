import os
import zipfile
import urllib.request

DATA_URL = "https://physionet.org/content/wearable-exam-stress/get-zip/1.0.0/"
DEST_ZIP_PATH = "../data/Data.zip"

def download_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size

    if total_size > 0:
        percent = downloaded / total_size * 100
        print(f"\rDownloading: {percent:.1f}%", end="")

os.makedirs("data", exist_ok=True)

#Download zip file

urllib.request.urlretrieve(DATA_URL, DEST_ZIP_PATH,  reporthook=download_progress)

#Extract zip file
print("Extracting dataset")
with zipfile.ZipFile(DEST_ZIP_PATH, 'r') as zip_ref:
    zip_ref.extractall("data/")
print("Dataset ready in data/ folder")

