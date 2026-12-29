"""Load every flwrlabs/pacs row in source order, without sampling a test split."""

import argparse
import json
from pathlib import Path

from .common import atomic_json

DOMAINS = ("art_painting", "cartoon", "photo", "sketch")
CLASSES = ("dog", "elephant", "giraffe", "guitar", "horse", "house", "person")


def validate_rows(rows):
    for i, (domain, label) in enumerate(rows):
        if domain not in DOMAINS or label not in range(len(CLASSES)):
            raise ValueError(f"Invalid PACS metadata in row {i}")


def prepare(parquet, root, seed=None):
    import pyarrow.parquet as pq

    root = Path(root)
    source = pq.ParquetFile(parquet)
    metadata = source.read(columns=["domain", "label"]).to_pydict()
    rows = list(zip(metadata["domain"], metadata["label"], strict=True))
    validate_rows(rows)
    if len(rows) != 9991 or len(set(rows)) != len(CLASSES) * len(DOMAINS):
        raise ValueError("Expected the complete 9,991-image flwrlabs/pacs dataset")
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    # Keep the encoded images unchanged.
    i = 0
    for batch in source.iter_batches(columns=["image"], batch_size=128):
        for item in batch.column(0).to_pylist():
            path = images / f"{i:05d}.jpg"
            if path.exists():
                if path.read_bytes() != item["bytes"]:
                    raise ValueError(f"Existing image differs at {path}. Choose another --out.")
            else:
                path.write_bytes(item["bytes"])
            i += 1
    manifest = root / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if list(map(tuple, saved["rows"])) != rows:
            raise ValueError("Existing PACS labels differ. Choose another --out.")
    else:
        atomic_json(manifest, {"rows": rows})
    print(f"{len(rows)} images in {root}, no holdout")


class PACS:
    domains = DOMAINS
    classnames = CLASSES

    def __init__(self, root, *, legacy_holdout=False):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        validate_rows(manifest["rows"])
        if legacy_holdout and not manifest.get("test"):
            raise ValueError("Old PACS checkpoints require their original split manifest")
        self.split_seed = manifest.get("seed") if legacy_holdout else None
        test = set(manifest["test"]) if legacy_holdout else set()
        self.train = {d: [] for d in DOMAINS}
        self.val = {d: [] for d in DOMAINS} if legacy_holdout else {}
        for i, (domain, label) in enumerate(manifest["rows"]):
            dest = self.val if i in test else self.train
            dest[domain].append((str(self.root / "images" / f"{i:05d}.jpg"), label))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="flwrlabs/pacs train parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    prepare(args.parquet, args.out, args.seed)
