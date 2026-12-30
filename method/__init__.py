"""ADU、OVDU 和 LUR 的统一调用入口。"""

from . import adu, lur, ovdu

# 入口延迟导入 PyTorch，保证在初始化 CUDA 之前完成设备选择。
METHODS = {"adu": adu.run, "ovdu": ovdu.run, "lur": lur.run}


def get_method(name):
    """Return the registered run(args, data, state, runs) generator function."""
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method {name!r}. Choose from {', '.join(METHODS)}.") from None


__all__ = ["METHODS", "adu", "get_method", "lur", "ovdu"]
