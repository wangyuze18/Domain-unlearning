"""Build the Office-Home train/val tree shared by ADU and OVDU."""

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DOMAINS = ("art", "clipart", "product", "real_world")
OFFICE_SHA256 = "4b3ee939c181e508109064c484d59bcff0386bdf15960e8d11305ee5c4bb81ff"
CLIP_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(
        (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    )
    tmp.replace(path)


def parse_name(name):
    parts = name.replace("\\", "/").split("/")
    if len(parts) < 3 or not parts[-1].lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    domain = parts[-3].lower().replace(" ", "_")
    if domain == "realworld":
        domain = "real_world"
    if domain not in DOMAINS or parts[-1].startswith("."):
        return None
    return DOMAINS.index(domain), parts[-2]


def split_rows(rows, seed, test_fraction):
    """Keep exact image duplicates together, even across domains and classes."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    rng = random.Random(seed)
    cells = defaultdict(set)
    counts = Counter()
    for r in rows:
        cells[r["d"], r["y"]].add(r["hash"])
        counts[r["hash"]] += 1
    # Reserve exact duplicates for training to avoid crossing the split boundary.
    test = set()
    for cell, values in sorted(cells.items()):
        candidates = sorted(h for h in values if counts[h] == 1)
        n = max(1, round(len(values) * test_fraction))
        n = min(n, len(candidates), len(values) - 1)
        if n < 1:
            raise ValueError(f"Insufficient unique samples for {cell}")
        test.update(rng.sample(candidates, n))
    for r in rows:
        r["test"] = r["hash"] in test
    return rows


def prepare(archive, root, seed=2026, fraction=0.2):
    if sha256(archive) != OFFICE_SHA256:
        raise ValueError("Expected OfficeHomeDataset_10072016.zip")
    images = root / "office_home_dg"
    with zipfile.ZipFile(archive) as z:
        pairs = sorted((key, name) for name in z.namelist() if (key := parse_name(name)))
        classes = sorted({cls for (_, cls), _ in pairs})
        if len(classes) != 65 or len({k for k, _ in pairs}) != 4 * 65:
            raise ValueError("Expected four domains and all 65 classes")
        rows = [
            {
                "d": d,
                "y": classes.index(cls),
                "name": name,
                "hash": hashlib.sha256(z.read(name)).hexdigest(),
            }
            for (d, cls), name in pairs
        ]
        split_rows(rows, seed, fraction)
        files = set()
        for row in rows:
            split = "val" if row["test"] else "train"
            name = Path(row["name"].replace("\\", "/")).name
            path = images / DOMAINS[row["d"]] / split / classes[row["y"]] / name
            if path in files:
                raise ValueError(f"Duplicate output path {path}")
            files.add(path)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(row["name"]))
            elif sha256(path) != row["hash"]:
                raise ValueError(f"Unexpected existing image {path}")
    if files != set(images.rglob("*.jpg")):
        raise ValueError(f"Unexpected images under {images}. Check the split.")
    atomic_json(
        root / "manifest.json",
        {
            "source_sha256": OFFICE_SHA256,
            "seed": seed,
            "test_fraction": fraction,
            "domains": DOMAINS,
            "classes": classes,
            "rows": rows,
        },
    )
    print(f"{len(rows)} images, {sum(r['test'] for r in rows)} test images in {images}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    prepare(args.archive, args.out)
