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


def _run_add_rms_norm_dynamic_quant_example() -> None:
    source = Path(__file__).with_name("add_rms_norm_dynamic_quant.py")

    # The example's cases and their checks live under a __main__ guard, so it
    # has to be executed under that name; importing it would only define the
    # kernel.
    original_argv = sys.argv
    try:
        sys.argv = [str(source)]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv


def test_add_rms_norm_dynamic_quant_accuracy(isolated_kernel_cache) -> None:
    # The example runs its eight cases (float16 and bfloat16, aligned shapes up
    # to 8192 x 2048 and padded ones such as 4093 x 4093) and compares y, xOut
    # and scale against golden_add_rms_norm_dynamic_quant. A failing case is
    # recorded rather than raised, and at the end the example calls sys.exit(1)
    # if any case failed; that SystemExit is reported by Pytest as a failure of
    # this test, after the per-case FAIL lines.
    _run_add_rms_norm_dynamic_quant_example()
