"""Read all Office-Home images, including existing train/val directory layouts."""

import argparse
import zipfile
from pathlib import Path

DOMAINS = ("art", "clipart", "product", "real_world")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


class OfficeHome:
    domains = DOMAINS

    def __init__(self, root):
        root = Path(root)
        self.root = (root / "office_home_dg").resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Missing {self.root}. Run python -m data.officehome data/OfficeHome.zip --out {root}"
            )
        self.train, self.classnames = load_splits(self.root)


def load_splits(root):
    """Merge legacy folders in class and filename order, with no holdout for new runs."""
    from torchvision.datasets import ImageFolder

    train = {}
    classes = None
    for domain in DOMAINS:
        directory = root / domain
        folders = [directory / s for s in ("train", "val") if (directory / s).is_dir()]
        if folders and any(p.is_dir() and p not in folders for p in directory.iterdir()):
            raise ValueError(f"Mixed Office-Home layouts under {directory}")
        train[domain] = []
        for path in folders or [directory]:
            folder = ImageFolder(path)
            if classes is None:
                classes = folder.classes
            elif folder.classes != classes:
                raise ValueError(f"Class folders in {path} differ from the other domains.")
            train[domain].extend(folder.samples)
        # 同时支持 domain/class 和 domain/{train,val}/class，合并后固定顺序。
        train[domain].sort(key=lambda pair: (pair[1], Path(pair[0]).name))
    return train, [name.replace("_", " ") for name in classes]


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


def prepare(archive, root):
    """Extract every image into domain/class. Existing split folders remain readable."""
    if __package__:
        from .common import atomic_json
    else:
        from common import atomic_json

    root = Path(root)
    images = root / "office_home_dg"
    manifest = root / "manifest.json"
    with zipfile.ZipFile(archive) as z:
        pairs = sorted((key, name) for name in z.namelist() if (key := parse_name(name)))
        classes = sorted({cls for (_, cls), _ in pairs})
        if len(classes) != 65 or len({k for k, _ in pairs}) != 4 * 65:
            raise ValueError("Expected four domains and all 65 classes")
        rows = [{"d": d, "y": classes.index(cls), "name": name} for (d, cls), name in pairs]
        files = {}
        for row in rows:
            name = Path(row["name"].replace("\\", "/")).name
            path = images / DOMAINS[row["d"]] / classes[row["y"]] / name
            if path in files:
                raise ValueError(f"Duplicate output path {path}")
            files[path] = row
        existing = {
            p for p in images.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
        }
        if existing.difference(files):
            raise ValueError(
                f"Existing data under {images}. Use it directly or prepare a new --out."
            )
        for path, row in files.items():
            if path not in existing:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(row["name"]))
    atomic_json(manifest, {"domains": DOMAINS, "classes": classes, "rows": rows})
    print(f"{len(rows)} images in {images}, no holdout")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    prepare(args.archive, args.out)
