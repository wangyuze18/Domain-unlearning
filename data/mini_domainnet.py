"""Mini-DomainNet using both published manifests as one 126-class image list."""

from pathlib import Path, PurePosixPath


class MiniDomainNet:
    domains = ("clipart", "painting", "real", "sketch")
    split_seed = None

    def __init__(self, root, *, legacy_holdout=False):
        self.root = Path(root)
        self.train, self.val = {}, {}
        names, seen = {}, set()
        for domain in self.domains:
            self.train[domain] = []
            for split in ("train", "test"):
                manifest = self.root / "splits_mini" / f"{domain}_{split}.txt"
                samples = []
                for line in manifest.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    filename, index = line.rsplit(maxsplit=1)
                    label = int(index)
                    path = PurePosixPath(filename)
                    if len(path.parts) != 3 or path.parts[0] != domain or ".." in path.parts:
                        raise ValueError(f"Invalid path in {manifest}: {filename}")
                    if path in seen:
                        raise ValueError(f"Duplicate sample in Mini-DomainNet: {path}")
                    seen.add(path)
                    name = path.parts[1].replace("_", " ")
                    if names.setdefault(label, name) != name:
                        raise ValueError(f"Inconsistent class name for label {label}")
                    samples.append((str(self.root / path), label))
                if not samples:
                    raise ValueError(f"Empty manifest: {manifest}")
                if legacy_holdout and split == "test":
                    self.val[domain] = samples
                else:
                    self.train[domain].extend(samples)
        if set(names) != set(range(126)) or len(set(names.values())) != 126:
            raise ValueError("Expected 126 distinct Mini-DomainNet classes")
        self.classnames = [names[i] for i in range(126)]
