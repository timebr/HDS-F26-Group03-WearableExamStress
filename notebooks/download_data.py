import os
import zipfile
import urllib.request

DATA_URL = "https://physionet.org/content/wearable-exam-stress/1.0.0/Data.zip"
DEST_ZIP_PATH = "data/Data.zip"

os.makedirs("data", exist_ok=True)

#Download zip file
print("Downloading dataset")
urllib.request.urlretrieve(DATA_URL, DEST_ZIP_PATH)

#Extract zip file
print("Extracting dataset")
with zipfile.ZipFile(DEST_ZIP_PATH, 'r') as zip_ref:
    zip_ref.extractall("data/")
print("Dataset ready in data/ folder")

