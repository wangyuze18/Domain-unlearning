"""Shared configuration, domain selection and experiment metadata."""

import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config"


def default_seed():
    import yaml

    return yaml.safe_load((CONFIG / "global.yaml").read_text(encoding="utf-8"))["seed"]


def validate_seed(seed):
    # NumPy's global RNG requires an unsigned 32-bit seed.
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")


def forget_domains(value, available):
    """Accept old single-domain settings and give each joint run a stable order."""
    domains = [value] if isinstance(value, str) else value
    if not isinstance(domains, list) or not domains or any(d not in available for d in domains):
        raise ValueError(f"forget must specify one or more domains from {available}")
    if len(set(domains)) != len(domains):
        raise ValueError("duplicate forget domains")
    if len(domains) == len(available):
        raise ValueError("at least one domain must be retained")
    return [d for d in available if d in domains]


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(
        (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    )
    tmp.replace(path)
