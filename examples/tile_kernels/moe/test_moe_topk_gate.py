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


# The example is written as Pytest cases that assert the selected indices
# against a stable topk, and its __main__ runs them through pytest.main(),
# which is how the legacy runner has been executing all of them. Registered
# here, they run in the operator Pytest session instead, over the example's
# own parameter set: ten (num_experts, num_topk) configurations, in its order,
# each against two token counts, for the forward and the backward kernel
# alike. A pull request runs the smallest and the largest configuration (the
# largest is also the only one that selects eight experts per token) and two
# in between; the other six are low_priority and wait for the scheduled run.
_EXPERT_CONFIGS = [(72, 6), (32, 6), (64, 6), (96, 6), (16, 6), (36, 6), (108, 6), (128, 6), (144, 6), (256, 8)]
_SMOKE_CONFIGS = frozenset({(16, 6), (72, 6), (144, 6), (256, 8)})


def _test_params() -> list:
    return [
        pytest.param(
            num_experts,
            num_topk,
            num_tokens,
            id=f"{num_experts}-{num_topk}-{num_tokens}",
            marks=() if (num_experts, num_topk) in _SMOKE_CONFIGS else pytest.mark.low_priority,
        )
        for num_experts, num_topk in _EXPERT_CONFIGS
        for num_tokens in (4001, 8001)
    ]


@pytest.mark.parametrize(("num_experts", "num_topk", "num_tokens"), _test_params())
def test_topk_gate_accuracy(num_experts, num_topk, num_tokens) -> None:
    example = _load_moe_topk_gate_example()
    example.test_topk_gate({"num_tokens": num_tokens, "num_experts": num_experts, "num_topk": num_topk})


@pytest.mark.parametrize(("num_experts", "num_topk", "num_tokens"), _test_params())
def test_topk_gate_backward_accuracy(num_experts, num_topk, num_tokens) -> None:
    example = _load_moe_topk_gate_example()
    example.test_topk_gate_backward({"num_tokens": num_tokens, "num_experts": num_experts, "num_topk": num_topk})
