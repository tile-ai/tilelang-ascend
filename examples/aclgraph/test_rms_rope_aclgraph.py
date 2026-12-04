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


def _run_rms_rope_aclgraph_example(*argv) -> None:
    source = Path(__file__).with_name("rms_rope_aclgraph.py")

    # The example captures RMS norm followed by RoPE into an NPU graph, replays
    # it and compares against the PyTorch reference under a __main__ guard, so
    # it has to be executed under that name; importing it would only define the
    # kernels. Its shape comes from its own CLI, hence sys.argv.
    original_argv = sys.argv
    try:
        sys.argv = [str(source), *argv]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv


def test_rms_rope_aclgraph_accuracy(restore_cache_switch) -> None:
    # The example's default shape (batch 16, 64 heads, hidden 512, RoPE dim 256)
    # is small enough to run as is. A mismatch surfaces as the AssertionError
    # torch.testing raises after the graph replay.
    _run_rms_rope_aclgraph_example()
