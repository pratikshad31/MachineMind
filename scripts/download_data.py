"""Download the AI4I 2020 dataset from UCI."""
import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile

import pandas as pd

from machinemind.config import RAW_CSV, RAW_DIR, DATASET_URL
from machinemind.data_io import COLUMN_MAP

ZIP_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
EXPECTED_ROWS = 10_000


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if RAW_CSV.exists() and not args.force:
        print(f"Already exists: {RAW_CSV}")
    else:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {ZIP_URL} ...")

        try:
            req = urllib.request.Request(
                ZIP_URL,
                headers={"User-Agent": "machinemind-download/0.1"}
            )

            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = resp.read()

            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                csv_names = [
                    n for n in zf.namelist()
                    if n.lower().endswith(".csv")
                ]

                if not csv_names:
                    raise RuntimeError("No CSV found inside ZIP")

                RAW_CSV.write_bytes(zf.read(csv_names[0]))

        except Exception as exc:
            print(f"Download failed: {exc}")
            print(f"Download manually from: {DATASET_URL}")
            return 1

    df = pd.read_csv(RAW_CSV)

    missing = set(COLUMN_MAP) - set(df.columns)

    if missing:
        print(f"Schema check FAILED: {sorted(missing)}")
        return 1

    if len(df) != EXPECTED_ROWS:
        print(f"WARNING: Expected 10000 rows, found {len(df)}")

    print(f"OK: {len(df)} rows, {df.shape[1]} columns")
    print(f"SHA-256: {sha256_of(RAW_CSV)}")
    print("Attribution: AI4I 2020 Predictive Maintenance Dataset, UCI, CC BY 4.0")

    return 0


if __name__ == "__main__":
    sys.exit(main())