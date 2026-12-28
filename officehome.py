"""Build the Office-Home train/val tree shared by all training methods."""

import argparse
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "config"
DOMAINS = ("art", "clipart", "product", "real_world")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def default_seed():
    import yaml

    return yaml.safe_load((CONFIG / "global.yaml").read_text(encoding="utf-8"))["seed"]


def validate_seed(seed):
    # NumPy's global RNG requires an unsigned 32-bit seed.
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")


def forget_domains(value):
    """Accept old single-domain settings and give each joint run a stable order."""
    domains = [value] if isinstance(value, str) else value
    if not isinstance(domains, list) or not domains or any(d not in DOMAINS for d in domains):
        raise ValueError(f"forget must specify one or more domains from {DOMAINS}")
    if len(set(domains)) != len(domains):
        raise ValueError("duplicate forget domains")
    if len(domains) == len(DOMAINS):
        raise ValueError("at least one domain must be retained")
    return [d for d in DOMAINS if d in domains]


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(
        (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    )
    tmp.replace(path)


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


def split_rows(rows, seed, test_fraction, *, duplicates=None, previous_test=None):
    """Keep exact image duplicates together, even across domains and classes."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    rng = random.Random(seed)
    cells = defaultdict(set)
    counts = Counter()
    duplicates = duplicates or {}
    for r in rows:
        image = duplicates.get(r["name"], r["name"])
        cells[r["d"], r["y"]].add(image)
        counts[image] += 1
    # Reserve exact duplicates for training to avoid crossing the split boundary.
    test = set()
    for cell, values in sorted(cells.items()):
        candidates = sorted(name for name in values if counts[name] == 1)
        n = max(1, round(len(values) * test_fraction))
        n = min(n, len(candidates), len(values) - 1)
        if n < 1:
            raise ValueError(f"Insufficient unique samples for {cell}")
        if previous_test is None:
            test.update(rng.sample(candidates, n))
        else:
            selected = previous_test.intersection(candidates)
            if len(selected) != n:
                raise ValueError(f"Existing split differs for {cell}. Use a new --out.")
            test.update(selected)
    for r in rows:
        r["test"] = r["name"] in test
    return rows


def prepare(archive, root, seed=None, fraction=0.2):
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
