import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    """Give the case its own kernel cache directory.

    The Example's main() clears the kernel cache before it compiles, and here
    that call happens inside every fork. Against the shared directory that
    would delete kernels the other operator tests in the same Pytest
    invocation are compiling into; against this one it deletes nothing anyone
    else holds.
    """
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _load_w4a4_matmul_example() -> ModuleType:
    source = Path(__file__).with_name("example_w4a4_matmul.py")
    spec = importlib.util.spec_from_file_location("_w4a4_matmul_example_for_test", source)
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


def test_w4a4_matmul_accuracy(isolated_kernel_cache) -> None:
    # main() parses its shape from the command line, so Pytest's arguments are
    # hidden while it runs and it takes its defaults (1024 x 1024 x 1024). It
    # quantizes integer-valued float16 inputs to int4, runs the int4 x int4
    # matmul and compares against the exact int32 product with
    # torch.testing.assert_close, so a mismatch is raised from inside it.
    example = _load_w4a4_matmul_example()
    original_argv = sys.argv
    try:
        sys.argv = [str(Path(__file__).with_name("example_w4a4_matmul.py"))]
        example.main()
    finally:
        sys.argv = original_argv
