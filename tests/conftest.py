import importlib.util
import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
HAS_LIBERO = importlib.util.find_spec("libero") is not None


def pytest_collection_modifyitems(config, items):
    if HAS_LIBERO:
        return
    skip = pytest.mark.skip(reason="未安装 LIBERO（在 conda 环境 libero 中运行）")
    for item in items:
        if "libero" in item.keywords:
            item.add_marker(skip)
