import os
import runpy
import sys
from pathlib import Path

import pytest


@pytest.fixture
def restore_cache_switch():
    """The Example's kernel module turns kernel caching off for the whole process.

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


def _run_sparse_flash_mla_api_example() -> None:
    source = Path(__file__).with_name("sparse_flash_mla_api.py")

    # The example imports its kernel and golden modules by name from its own
    # directory, and its scenarios and checks live under a __main__ guard, so it
    # has to be executed under that name with that directory importable.
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    original_argv = sys.argv
    try:
        sys.argv = [str(source)]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv


def test_sparse_flash_mla_api_accuracy(restore_cache_switch) -> None:
    # The example runs the FAST_SCENARIOS of sparse_flash_mla_golden in
    # bfloat16. check_result and check_lse assert that at least 99.5% of the
    # output and LSE elements are within tolerance and that the largest
    # normalized error stays below 10.
    _run_sparse_flash_mla_api_example()
