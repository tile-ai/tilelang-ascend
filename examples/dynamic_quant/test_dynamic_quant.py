import runpy
import sys
from pathlib import Path

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    """Give the case its own kernel cache directory.

    The Example clears the kernel cache before it compiles, and here that
    happens inside every fork. Against the shared directory that would delete
    kernels the other operator tests in the same Pytest invocation are
    compiling into; against this one it deletes nothing anyone else holds.
    """
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _run_dynamic_quant_example(*argv) -> None:
    source = Path(__file__).with_name("dynamic_quant.py")

    # The example compiles the kernel and compares against its golden reference
    # under a __main__ guard, so it has to be executed under that name; importing
    # it would only define the kernel. Its own CLI chooses the dtype, which is
    # why the arguments go through sys.argv.
    original_argv = sys.argv
    try:
        sys.argv = [str(source), *argv]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv


# The two input dtypes the example's CLI accepts; its default shape (1024 x 512).
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_dynamic_quant_accuracy(dtype: str, isolated_kernel_cache) -> None:
    # The scale is checked with torch.testing.assert_close and the int8 output
    # by its maximum difference and matched ratio; both raise on a mismatch.
    _run_dynamic_quant_example("--dtype", dtype)
