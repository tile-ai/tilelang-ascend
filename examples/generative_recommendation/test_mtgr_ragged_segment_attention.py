import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    """Give the case its own kernel cache directory.

    The Example's test() clears the kernel cache before it compiles, and here
    that call happens inside every fork. Against the shared directory that
    would delete kernels the other operator tests in the same Pytest invocation
    are compiling into; against this one it deletes nothing anyone else holds.
    """
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _load_mtgr_ragged_segment_attention_example() -> ModuleType:
    source = Path(__file__).with_name("mtgr_ragged_segment_attention.py")
    spec = importlib.util.spec_from_file_location("_mtgr_ragged_segment_attention_example_for_test", source)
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


# A ragged batch: the segment lengths of each request, the rule each segment is
# scored under, and how much of the request was already cached. The first is
# the example's own; the second is the same shape of problem an order of
# magnitude smaller, which is enough to catch a kernel that mis-indexes a
# segment boundary without paying for the long one twice.
CONFIGS = {
    "example": {
        "H": 8,
        "D": 128,
        "seg_lengths": [[1600, 8] + [5] * 1 + [1200]],
        "rules": [0, 1] + [2] * 1 + [2],
        "matched_prefix_arr": [0],
    },
    "short_segments": {
        "H": 8,
        "D": 128,
        "seg_lengths": [[256, 8, 5, 128]],
        "rules": [0, 1, 2, 2],
        "matched_prefix_arr": [0],
    },
}


@pytest.mark.parametrize("case", sorted(CONFIGS), ids=sorted(CONFIGS))
def test_mtgr_ragged_segment_attention_accuracy(case: str, isolated_kernel_cache) -> None:
    # No default device is set here, unlike the tests of the examples that build
    # their tensors without naming one: this example moves each of its own to
    # the accelerator and keeps the mask on the host, so a default would put the
    # two on different devices. The example's __main__ does not set one either.
    _load_mtgr_ragged_segment_attention_example().test(CONFIGS[case])
