import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_moe_topk_gate_example() -> ModuleType:
    source = Path(__file__).with_name("moe_topk_gate.py")
    spec = importlib.util.spec_from_file_location("_moe_topk_gate_example_for_test", source)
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


# The example is already written as Pytest cases and asserts the selected
# indices against a stable topk, but nothing collects it: the legacy runner
# skips test_*.py by name and this file is not one. Its own parameter set is
# ten (num_experts, num_topk) configurations, each against two token counts,
# for the forward and the backward kernel alike, which is more than a
# per-commit run needs. These take the smallest and the largest configuration
# (the largest is also the only one that selects eight experts per token) and
# two in between.
_EXPERT_CONFIGS = [(16, 6), (72, 6), (144, 6), (256, 8)]


@pytest.mark.parametrize("num_tokens", [4001, 8001])
@pytest.mark.parametrize(("num_experts", "num_topk"), _EXPERT_CONFIGS)
def test_topk_gate_accuracy(num_tokens, num_experts, num_topk) -> None:
    example = _load_moe_topk_gate_example()
    example.test_topk_gate_accuracy({"num_tokens": num_tokens, "num_experts": num_experts, "num_topk": num_topk})


@pytest.mark.parametrize("num_tokens", [4001, 8001])
@pytest.mark.parametrize(("num_experts", "num_topk"), _EXPERT_CONFIGS)
def test_topk_gate_backward_accuracy(num_tokens, num_experts, num_topk) -> None:
    example = _load_moe_topk_gate_example()
    example.test_topk_gate_backward_accuracy({"num_tokens": num_tokens, "num_experts": num_experts, "num_topk": num_topk})
