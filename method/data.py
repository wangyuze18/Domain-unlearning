"""One Office-Home split, class partition and few-shot sampler for both methods."""

from pathlib import Path
from types import SimpleNamespace

from torch.utils.data import DataLoader

from method.ovdu.OVDU.dataloaders import officehome
from method.ovdu.OVDU.dataloaders.data_loading import ImagePathDataset, build_support
from officehome import DOMAINS


class DomainImages(ImagePathDataset):
    """ADU needs the domain ID in its mixed batches."""

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        domain = Path(path).parents[2].name  # domain/split/class/image
        return {"img": image, "label": label, "domain": DOMAINS.index(domain)}


class OfficeHome:
    def __init__(self, root, cfg):
        self.root = (root / "office_home_dg").resolve()
        self.train, self.val, self.classnames, _ = officehome.load(
            SimpleNamespace(data_root=self.root)
        )
        self.cfg = cfg
        self.others = [d for d in DOMAINS if d != cfg.forget]

    def support(self, gamma):
        cfg = self.cfg
        forget, retain, seen, heldout = build_support(
            self.train, cfg.forget, self.others, cfg.shots, gamma, cfg.class_seed
        )
        return (
            forget,
            retain,
            {
                "seen": seen,
                "heldout": heldout,
                "n_forget": len(forget),
                "n_retain": len(retain),
            },
        )

    def loader(self, rows, transform, batch_size, workers, *, shuffle=False, with_domain=False):
        dataset = DomainImages if with_domain else ImagePathDataset
        return DataLoader(
            dataset(self.root, rows, transform),
            batch_size=batch_size,
            num_workers=workers,
            shuffle=shuffle,
            drop_last=with_domain and shuffle and len(rows) >= batch_size,
            pin_memory=True,
        )
