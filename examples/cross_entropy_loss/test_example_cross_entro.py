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


def _load_cross_entro_example() -> ModuleType:
    source = Path(__file__).with_name("example_cross_entro.py")
    spec = importlib.util.spec_from_file_location("_cross_entro_example_for_test", source)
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


def test_cross_entropy_loss_accuracy(isolated_kernel_cache) -> None:
    # main() takes its arguments as a list, so an empty one gives the example's
    # defaults without touching sys.argv. It seeds once and runs every case the
    # example lists (float16, float32 and bfloat16, small blocks, class counts up
    # to 262144 and ones that do not divide the block); check_case() compares
    # the loss and log-probabilities with torch.testing.assert_close, so the
    # first mismatch is raised from inside it.
    _load_cross_entro_example().main([])
