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


def _load_compile_flags_example() -> ModuleType:
    source = Path(__file__).with_name("compile_flags_example.py")
    spec = importlib.util.spec_from_file_location("_compile_flags_example_for_test", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load example module: {source}")

    module = importlib.util.module_from_spec(spec)
    original_argv = sys.argv
    try:
        # The example parses its shape at import time; hide Pytest's arguments
        # so it takes its own defaults.
        sys.argv = [str(source)]
        spec.loader.exec_module(module)
    finally:
        sys.argv = original_argv

    return module


def test_compile_flags_example_accuracy(isolated_kernel_cache) -> None:
    # This example has no main guard: at module level it compiles the same
    # kernel once with custom Bisheng flags and once with the defaults, and
    # compares both outputs against torch.sigmoid. Executing the module is
    # running the check, and a mismatch in either kernel surfaces as the
    # AssertionError torch.testing raises.
    _load_compile_flags_example()
