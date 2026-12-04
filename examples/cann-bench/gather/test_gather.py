import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def restore_cache_switch():
    """The Example turns kernel caching off for the whole process on import.

    Under --forked that ends with the fork; without it, put the switch back so
    the tests that follow in the same process are not affected.
    """
    import tilelang

    was_enabled = tilelang.is_cache_enabled()
    try:
        yield
    finally:
        if was_enabled:
            tilelang.enable_cache()
        else:
            tilelang.disable_cache()


def _load_gather_example() -> ModuleType:
    source = Path(__file__).with_name("gather.py")
    spec = importlib.util.spec_from_file_location("_gather_example_for_test", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load example module: {source}")

    module = importlib.util.module_from_spec(spec)
    original_argv = sys.argv
    try:
        sys.argv = [str(source)]
        spec.loader.exec_module(module)
    finally:
        sys.argv = original_argv

    return module


# The example's own case table from its __main__, unchanged: x shape, index
# shape, x dtype, index dtype, gather dimension, and the value ranges of x and
# of the indices. It covers the int64 path, int8, unaligned and 3D to 5D shapes,
# +-inf and NaN inputs.
_CASES = [
    (1, [1024, 1024], [512, 1024], "float16", "int32", 0, [[-1, 1], [0, 1023]]),
    (2, [2048, 2048], [1024, 2048], "float32", "int64", 0, [[-2, 2], [0, 2047]]),
    (3, [4096, 4096], [2048, 4096], "bfloat16", "int32", 0, [[-3, 3], [0, 4095]]),
    (4, [8192, 8192], [4096, 8192], "int32", "int32", 0, [[-1000, 1000], [0, 8191]]),
    (5, [4096, 4096], [4096, 4096], "int64", "int64", 0, [[-100000, 100000], [0, 4095]]),
    (6, [16384, 8192], [8192, 8192], "int8", "int32", 0, [[-128, 127], [0, 16383]]),
    (7, [1023, 1023], [511, 1023], "float16", "int64", 1, [[-0.1, 0.1], [0, 1022]]),
    (8, [1009, 1021], [505, 1021], "float32", "int32", 0, [[-1, 2], [0, 1008]]),
    (9, [1537, 769], [769, 769], "bfloat16", "int64", 0, [[-5, 10], [0, 1536]]),
    (10, [363, 367, 373], [181, 367, 373], "float16", "int32", 1, [[-50, 100], [0, 362]]),
    (11, [2049, 513], [1024, 513], "float32", "int64", 0, [[-65504, 65504], [0, 2048]]),
    (12, [3, 7, 13, 4001], [2, 7, 13, 4001], "bfloat16", "int32", 1, [[-88, 88], [0, 2]]),
    (13, [1000003], [1000], "float32", "int64", 0, [["-inf", "inf"], [0, 1000002]]),
    (14, [11, 13, 17, 67, 67], [7, 13, 17, 67, 67], "float16", "int32", 1, [["nan", "nan"], [0, 10]]),
    (15, [3, 7, 11, 13, 1013], [2, 7, 11, 13, 1013], "float32", "int64", 1, [[0, 0], [0, 2]]),
    (16, [512, 2049], [256, 2049], "bfloat16", "int32", 0, [[-0.5, 0.5], [0, 511]]),
    (17, [255, 8193], [127, 8193], "float16", "int64", 0, [[-1, 3], [0, 254]]),
    (18, [4097, 511], [2048, 511], "float32", "int32", 0, [[-1000, 1000], [0, 4096]]),
    (19, [2, 511, 2049], [2, 255, 2049], "bfloat16", "int64", 1, [[-0.2, 0.2], [0, 510]]),
    (20, [4, 255, 2049], [4, 127, 2049], "float32", "int32", 2, [[-3, 6], [0, 254]]),
]


@pytest.mark.parametrize(
    ("case_id", "x_shape", "idx_shape", "x_dtype", "idx_dtype", "dim", "value_range"),
    _CASES,
    ids=[f"case{case[0]:02d}" for case in _CASES],
)
def test_gather_accuracy(case_id, x_shape, idx_shape, x_dtype, idx_dtype, dim, value_range, restore_cache_switch) -> None:
    import torch

    # run_gather() raises on a mismatch: integer outputs must be equal, NaN
    # positions must match, and floating outputs go through
    # torch.testing.assert_close. The example's __main__ catches that to print a
    # summary and never fails, so each case calls run_gather() directly.
    torch.manual_seed(42)
    _load_gather_example().run_gather(case_id, x_shape, idx_shape, x_dtype, idx_dtype, dim, value_range)
