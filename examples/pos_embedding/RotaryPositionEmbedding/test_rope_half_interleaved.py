import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_rope_half_interleaved_example() -> ModuleType:
    source = Path(__file__).with_name("rope_half_interleaved.py")
    spec = importlib.util.spec_from_file_location("_rope_half_interleaved_example_for_test", source)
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


def test_rope_half_interleaved_accuracy() -> None:
    # test_rope_l0() runs the example's six L0 gate cases (interleaved and half
    # layouts, float16 and bfloat16, TND and BSND) against the reference and
    # returns whether all of them matched. It reports a mismatch by printing
    # [PRECISION_FAIL] and returning False rather than raising, so the result is
    # asserted here. L0 is the level the example runs by default.
    assert _load_rope_half_interleaved_example().test_rope_l0(), "L0 precision cases failed, see [PRECISION_FAIL] above"


@pytest.mark.low_priority
def test_rope_half_interleaved_l1_accuracy() -> None:
    # The L1 functional cases (irregular and tail shapes, varied rope_dim and
    # head counts) extend the L0 gate. The example runs them only when asked,
    # so here they are left to the daily and full runs.
    assert _load_rope_half_interleaved_example().test_rope_l1(), "L1 precision cases failed, see [PRECISION_FAIL] above"
