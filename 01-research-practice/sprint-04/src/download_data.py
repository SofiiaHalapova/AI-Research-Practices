"""Download and extract ASVspoof 2019 Logical Access (LA.zip) into data/."""

import argparse
import urllib.request
import zipfile
from pathlib import Path

LA_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip"


def download_and_extract(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "LA.zip"
    la_dir = data_dir / "LA"

    if (la_dir / "ASVspoof2019_LA_cm_protocols").exists():
        print(f"Dataset already extracted at {la_dir}")
        return

    if not zip_path.exists():
        print(f"Downloading {LA_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(LA_URL, zip_path)
        print("Download complete.")
    else:
        print(f"Using existing archive {zip_path}")

    print(f"Extracting {zip_path} -> {data_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    print(f"Extraction complete: {la_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    download_and_extract(args.data_dir)
