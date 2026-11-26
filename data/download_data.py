"""Download the raw data for the project into data/raw/.

Dataset: AI Peer Review Detection Benchmark (Intel Labs)
https://huggingface.co/datasets/IntelLabs/AI-Peer-Review-Detection-Benchmark
"""

import json
import shutil
import urllib.request
from pathlib import Path

REPO = "IntelLabs/AI-Peer-Review-Detection-Benchmark"
API_URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"
FILE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/"

# What we use
SPLITS = ["calibration", "test"]
MODELS = ["claude", "gemini", "gpt4o"]
EXTRA_FILES = ["README.md", "LICENSE.md"]

TARGET_DIR = Path(__file__).resolve().parent / "raw" / "intel_peer_review"


def open_url(url):
    """Open a URL with a plain user agent (the default one is sometimes refused)."""
    request = urllib.request.Request(url, headers={"User-Agent": "sda-project-download"})
    return urllib.request.urlopen(request, timeout=60)


def list_wanted_files():
    """Return (path, size in bytes) for every file of the dataset that we use."""
    with open_url(API_URL) as response:
        entries = json.load(response)

    wanted = []
    for entry in entries:
        if entry["type"] != "file":
            continue
        path = entry["path"]
        parts = path.split("/")
        is_data_file = len(parts) == 3 and parts[0] in SPLITS and parts[1] in MODELS
        if is_data_file or path in EXTRA_FILES:
            wanted.append((path, entry["size"]))
    return sorted(wanted)


def download_file(path, target):
    """Download one file of the dataset to target, via a temporary .part file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with open_url(FILE_URL + path) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out)
    partial.replace(target)


def download_all(target_dir=TARGET_DIR):
    """Download every wanted file that is missing or incomplete. Returns True if all are present."""
    files = list_wanted_files()
    total_mb = sum(size for _, size in files) / 1e6
    print(f"{len(files)} files, {total_mb:.0f} MB in total -> {target_dir}")

    downloaded = 0
    for number, (path, size) in enumerate(files, start=1):
        target = target_dir / path
        if target.exists() and target.stat().st_size == size:
            continue
        print(f"[{number}/{len(files)}] {path} ({size / 1e6:.1f} MB)")
        download_file(path, target)
        downloaded += 1

    wrong = [path for path, size in files
             if not (target_dir / path).exists() or (target_dir / path).stat().st_size != size]
    print(f"Downloaded {downloaded} file(s), {len(files) - downloaded} were already present.")
    if wrong:
        print("These files are missing or have the wrong size, run the script again:")
        for path in wrong:
            print("  ", path)
        return False
    print("All files are present and have the expected size.")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if download_all() else 1)
