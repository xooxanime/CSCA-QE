"""Script to download official IndicQE-APE benchmark splits from Hugging Face."""
import os
import shutil
from huggingface_hub import hf_hub_download

REPO_ID = "surrey-nlp/IndicQE-APE"
REPO_TYPE = "dataset"
RAW_DIR = os.path.join("data", "raw")

FILES_TO_DOWNLOAD = {
    "data/all/train.parquet": os.path.join(RAW_DIR, "train.parquet"),
    "data/all/validation.parquet": os.path.join(RAW_DIR, "validation.parquet"),
    "data/all/test.parquet": os.path.join(RAW_DIR, "test.parquet"),
    "data/challenge/test.parquet": os.path.join(RAW_DIR, "challenge_test.parquet"),
}

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"Downloading official IndicQE-APE files from {REPO_ID} to {RAW_DIR}...")
    for remote_path, local_path in FILES_TO_DOWNLOAD.items():
        if os.path.exists(local_path):
            print(f"Already exists: {local_path} ({os.path.getsize(local_path) / (1024*1024):.2f} MB)")
            continue
        print(f"Downloading {remote_path} -> {local_path}...")
        downloaded_cache = hf_hub_download(
            repo_id=REPO_ID,
            filename=remote_path,
            repo_type=REPO_TYPE
        )
        shutil.copyfile(downloaded_cache, local_path)
        print(f"Saved: {local_path} ({os.path.getsize(local_path) / (1024*1024):.2f} MB)")
    print("Download completed successfully.")

if __name__ == "__main__":
    main()

