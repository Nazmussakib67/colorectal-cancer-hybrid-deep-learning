"""Download NCT-CRC-HE-100K and CRC-VAL-HE-7K and write them as image folders.

Uses the Hugging Face mirror of Zenodo record 1214456 (dataset 1aurent/NCT-CRC-HE,
CC-BY-4.0), which is usually much faster than Zenodo from cloud notebooks.
Images are written unchanged, in the layout pipeline.py expects:

    data/NCT-CRC-HE-100K/<CLASS>/<image>
    data/CRC-VAL-HE-7K/<CLASS>/<image>

Usage:  python download_data.py --data data
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "1aurent/NCT-CRC-HE"
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
SPLITS = {  # parquet prefix on Hugging Face -> folder name used by pipeline.py
    "NCT_CRC_HE_100K": ("NCT-CRC-HE-100K", 100_000),
    "CRC_VAL_HE_7K": ("CRC-VAL-HE-7K", 7_180),
}


def extension(data: bytes, path: str) -> str:
    if path and Path(path).suffix:
        return Path(path).suffix
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:2] == b"\xff\xd8":
        return ".jpg"
    return ".tif"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default="hf_cache", help="temporary download folder, deleted afterwards")
    args = ap.parse_args()

    data, cache = Path(args.data), Path(args.cache)
    print(f"Downloading parquet files from huggingface.co/datasets/{REPO_ID} ...")
    local = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=[f"data/{prefix}-*.parquet" for prefix in SPLITS],
        local_dir=cache,
    )

    for prefix, (folder, expected) in SPLITS.items():
        out = data / folder
        if out.exists():
            shutil.rmtree(out)
        for c in CLASSES:
            (out / c).mkdir(parents=True, exist_ok=True)

        files = sorted(Path(local, "data").glob(f"{prefix}-*.parquet"))
        if not files:
            raise SystemExit(f"No parquet files found for {prefix}")
        counts, n = Counter(), 0
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=["image", "label"]):
                for img, label in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                    cls = CLASSES[label]
                    raw, path = img["bytes"], img.get("path") or ""
                    name = Path(path).name if path else f"{cls}-{n:06d}{extension(raw, path)}"
                    (out / cls / name).write_bytes(raw)
                    counts[cls] += 1
                    n += 1
        print(f"{folder}: {n} images  " + "  ".join(f"{c}={counts[c]}" for c in CLASSES))
        if n != expected:
            print(f"  WARNING: expected {expected} images, got {n}")

    shutil.rmtree(cache, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    main()
