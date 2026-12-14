import runpy
import sys
from pathlib import Path

import pytest


@pytest.fixture
def restore_cache_switch():
    """The Example turns kernel caching off for the whole process.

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


def _run_group_norm_example() -> None:
    source = Path(__file__).with_name("example_group_norm.py")

    # The example's cases and their checks live under a __main__ guard, so it
    # has to be executed under that name; importing it would only define the
    # kernels.
    original_argv = sys.argv
    try:
        sys.argv = [str(source)]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv


def test_group_norm_accuracy(restore_cache_switch) -> None:
    # The example runs its 20 cases (3D to 5D shapes, unaligned channel and
    # spatial sizes, inf/nan inputs, all zeros) and checks each against
    # golden_group_norm by mean relative and max absolute error per dtype. A
    # failing case is recorded rather than raised, and at the end the example
    # calls exit(1) if any case failed; that SystemExit is reported by Pytest
    # as a failure of this test, after the per-case [PRECISION_FAIL] lines.
    _run_group_norm_example()
