import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_causal_conv1d_decode_example() -> ModuleType:
    source = Path(__file__).with_name("causal_conv1d_decode.py")
    spec = importlib.util.spec_from_file_location("_causal_conv1d_decode_example_for_test", source)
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


# The names of the example's REF_CHECK_CONFIGS, in its order.
@pytest.mark.parametrize("config_name", ["decode_bs1_sl1", "qwen35_2b_tp2_decode_bs1_sl1"])
def test_causal_conv1d_decode_accuracy(config_name: str) -> None:
    # _run_ref_check() runs one decode step with SiLU and compares both the
    # output and the updated conv state against the PyTorch reference with
    # torch.testing.assert_close, so a mismatch is raised from inside it.
    example = _load_causal_conv1d_decode_example()
    configs = {config["name"]: config for config in example.REF_CHECK_CONFIGS}
    example._run_ref_check(configs[config_name])
