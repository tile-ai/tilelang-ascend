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


def _run_xattention_expert_v2_example(*argv) -> None:
    import torch

    source = Path(__file__).parent / "expert_v2" / "kernel.py"

    # The example builds its tensors and compares against reference_attention
    # under a __main__ guard, so it has to be executed under that name;
    # importing it would only define the kernel. It also sets the default
    # device; restoring it keeps that choice from reaching whatever else shares
    # the process.
    previous = torch.get_default_device()
    original_argv = sys.argv
    try:
        sys.argv = [str(source), *argv]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv
        torch.set_default_device(previous)


def test_xattention_expert_v2_accuracy(restore_cache_switch) -> None:
    # Without arguments the example checks its two default shapes (1 request of
    # 128 beams over 1024 shared tokens, 2 requests of 256 beams over 2048),
    # running each kernel three times against the reference. Its --all-cases
    # matrix of 18 shapes is the extended set and is not run per commit.
    _run_xattention_expert_v2_example()
