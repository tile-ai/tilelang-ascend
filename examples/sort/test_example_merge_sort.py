import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    # The example clears the cache when imported. Isolate it before loading the
    # module so parallel operator tests do not lose their compilation artifacts.
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _load_merge_sort_example() -> ModuleType:
    source = Path(__file__).with_name("example_merge_sort.py")
    spec = importlib.util.spec_from_file_location("_merge_sort_example_for_test", source)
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


def test_merge_sort_accuracy(isolated_kernel_cache) -> None:
    import torch

    example = _load_merge_sort_example()
    # Keep the example's seed and case order so each case consumes the same
    # random stream as the original main() on the same runtime.
    torch.manual_seed(42)
    failed_ways = []
    for merge_num in (2, 3, 4):
        if not example.test_merge(merge_num):
            failed_ways.append(merge_num)

    assert not failed_ways, f"Merge sort failed for these way counts: {failed_ways}"
