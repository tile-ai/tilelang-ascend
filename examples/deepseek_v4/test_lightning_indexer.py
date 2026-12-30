import runpy
import sys
from pathlib import Path

import pytest


def _run_lightning_indexer_example(*argv) -> None:
    import torch

    source = Path(__file__).with_name("lightning_indexer.py")

    # The example's layouts and their checks live under a __main__ guard, so it
    # has to be executed under that name; importing it would only define the
    # kernel. Its first argument selects the layout. It also sets the default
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


# The four query/key layouts the example checks when run with "all".
@pytest.mark.parametrize("layout", ["bsnd_bsnd", "bsnd_pa", "tnd_tnd", "tnd_pa"])
def test_lightning_indexer_accuracy(layout: str) -> None:
    # Each layout compares the selected indices and scores against
    # cpu_lightning_indexer row by row and raises an AssertionError on a
    # mismatch.
    _run_lightning_indexer_example(layout)
