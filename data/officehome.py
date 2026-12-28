"""Prepare Office-Home and read its per-domain train/val image folders."""

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

DOMAINS = ("art", "clipart", "product", "real_world")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


class OfficeHome:
    """Read a prepared dataset without choosing any forget domains or classes."""

    domains = DOMAINS

    def __init__(self, root):
        root = Path(root)
        self.root = (root / "office_home_dg").resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Missing {self.root}. Run python -m data.officehome data/OfficeHome.zip --out {root}"
            )
        manifest = root / "manifest.json"
        self.split_seed = None
        if manifest.is_file():
            self.split_seed = json.loads(manifest.read_text(encoding="utf-8")).get("seed")
        self.train, self.val, self.classnames = load_splits(self.root)


def load_splits(root):
    """Use the same sorted class IDs for every domain and both splits."""
    from torchvision.datasets import ImageFolder

    train, val = {}, {}
    classes = None
    for domain in DOMAINS:
        for split, dest in (("train", train), ("val", val)):
            folder = ImageFolder(root / domain / split)
            if classes is None:
                classes = folder.classes
            elif folder.classes != classes:
                raise ValueError(f"Class folders in {domain}/{split} differ from art/train.")
            dest[domain] = folder.samples
    return train, val, [name.replace("_", " ") for name in classes]


def parse_name(name):
    parts = name.replace("\\", "/").split("/")
    if len(parts) < 3 or not parts[-1].lower().endswith(IMAGE_SUFFIXES):
        return None
    domain = parts[-3].lower().replace(" ", "_")
    if domain == "realworld":
        domain = "real_world"
    if domain not in DOMAINS or parts[-1].startswith("."):
        return None
    if parts[-2] in ("", ".", "..") or ":" in parts[-2] or ":" in parts[-1]:
        raise ValueError(f"Invalid image path: {name}")
    return DOMAINS.index(domain), parts[-2]


def duplicate_sources(archive, rows):
    """Only read image contents for groups with the same uncompressed size."""
    by_size = defaultdict(list)
    for row in rows:
        name = row["name"]
        by_size[archive.getinfo(name).file_size].append(name)
    duplicates = {}
    for names in by_size.values():
        if len(names) < 2:
            continue
        first = {}
        for name in names:
            original = first.setdefault(archive.read(name), name)
            if original != name:
                duplicates[name] = original
    return duplicates


def prepare(archive, root, seed=None, fraction=0.2):
    # Support both python -m data.officehome and python data/officehome.py.
    if __package__:
        from .common import atomic_json, default_seed, validate_seed
        from .dataloader import split_rows
    else:
        from common import atomic_json, default_seed, validate_seed
        from dataloader import split_rows

    root = Path(root)
    if seed is None:
        seed = default_seed()
    validate_seed(seed)
    images = root / "office_home_dg"
    manifest = root / "manifest.json"
    with zipfile.ZipFile(archive) as z:
        pairs = sorted((key, name) for name in z.namelist() if (key := parse_name(name)))
        classes = sorted({cls for (_, cls), _ in pairs})
        if len(classes) != 65 or len({k for k, _ in pairs}) != 4 * 65:
            raise ValueError("Expected four domains and all 65 classes")
        rows = [{"d": d, "y": classes.index(cls), "name": name} for (d, cls), name in pairs]
        # Preserve existing experiments even when the original sampling order differed.
        previous_test = None
        if manifest.is_file():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved.get("seed") == seed and saved.get("test_fraction") == fraction:
                prior = {r["name"]: r["test"] for r in saved.get("rows", [])}
                if prior.keys() == {r["name"] for r in rows}:
                    previous_test = {name for name, test in prior.items() if test}
        split_rows(
            rows, seed, fraction, duplicates=duplicate_sources(z, rows), previous_test=previous_test
        )
        files = {}
        for row in rows:
            split = "val" if row["test"] else "train"
            name = Path(row["name"].replace("\\", "/")).name
            path = images / DOMAINS[row["d"]] / split / classes[row["y"]] / name
            if path in files:
                raise ValueError(f"Duplicate output path {path}")
            files[path] = row
        # Refuse to mix two splits before writing any images into an existing tree.
        existing = {
            p for p in images.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
        }
        if existing.difference(files):
            raise ValueError(f"Unexpected images under {images}. Use a new --out for a new split.")
        for path, row in files.items():
            if path not in existing:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(row["name"]))
    atomic_json(
        manifest,
        {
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
    p.add_argument("--seed", type=int, help="split seed (default from config/global.yaml)")
    args = p.parse_args()
    prepare(args.archive, args.out, seed=args.seed)
