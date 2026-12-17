import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    """Give the case its own kernel cache directory.

    The Example clears the kernel cache when it is imported, and here that
    import happens inside every fork. Against the shared directory that would
    delete kernels the other operator tests in the same Pytest invocation are
    compiling into; against this one it deletes nothing anyone else holds.
    """
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _load_linear_attention_normalize_example() -> ModuleType:
    source = Path(__file__).with_name("linear_attention_normalize.py")
    spec = importlib.util.spec_from_file_location("_linear_attention_normalize_example_for_test", source)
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


def test_linear_attention_normalize_accuracy(isolated_kernel_cache) -> None:
    # This example has no main guard: it builds its tensors, runs the kernel and
    # compares against ref_linear_attention at module level, so executing the
    # module is running the check and a mismatch surfaces as the AssertionError
    # torch.testing raises.
    _load_linear_attention_normalize_example()
