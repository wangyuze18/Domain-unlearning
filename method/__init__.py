"""Office-Home data, training and domain unlearning methods."""

from . import adu, lur, ovdu

# Entry modules defer PyTorch imports until the caller has selected the CUDA device.
METHODS = {"adu": adu.run, "ovdu": ovdu.run, "lur": lur.run}


def get_method(name):
    """Return the registered run(args, data, state, runs) generator function."""
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method {name!r}. Choose from {', '.join(METHODS)}.") from None


__all__ = ["METHODS", "get_method", "adu", "ovdu", "lur"]
