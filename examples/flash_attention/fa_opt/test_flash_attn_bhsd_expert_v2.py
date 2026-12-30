import runpy
import sys
from pathlib import Path

import pytest


@pytest.fixture
def restore_cache_switch():
    """The Example turns kernel caching off for the whole process on import.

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


def _run_flash_attn_bhsd_expert_v2_example(*argv) -> None:
    import torch

    source = Path(__file__).parent / "expert_v2" / "kernel.py"

    # The example builds its tensors and compares against the reference under a
    # __main__ guard, so it has to be executed under that name; importing it
    # would only define the kernel. It also sets the default device; restoring
    # it keeps that choice from reaching whatever else shares the process.
    previous = torch.get_default_device()
    original_argv = sys.argv
    try:
        sys.argv = [str(source), *argv]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv
        torch.set_default_device(previous)


def test_flash_attn_bhsd_expert_v2_accuracy(restore_cache_switch) -> None:
    # The example's own defaults (batch 1, sequence 4096, 12 query heads over
    # one key/value head, head dimension 128) are already small, so they are
    # kept. A mismatch against ref_flash_attn surfaces as the AssertionError
    # torch.testing raises.
    _run_flash_attn_bhsd_expert_v2_example()
