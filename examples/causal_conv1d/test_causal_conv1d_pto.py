import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    """Give the case its own kernel cache directory.

    The Example's _run_test() clears the kernel cache before it compiles, and
    here that call happens inside every fork. Against the shared directory that
    would delete kernels the other operator tests in the same Pytest invocation
    are compiling into; against this one it deletes nothing anyone else holds.
    """
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _load_causal_conv1d_pto_example() -> ModuleType:
    source = Path(__file__).with_name("causal_conv1d_pto.py")
    spec = importlib.util.spec_from_file_location("_causal_conv1d_pto_example_for_test", source)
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


# The two dtypes the example's __main__ runs, in its order.
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_causal_conv1d_pto_accuracy(dtype_name: str, isolated_kernel_cache) -> None:
    import torch

    # Same kernel and check as causal_conv1d.py, compiled for target="pto".
    # _run_test() compares against causal_conv1d_fn_ref with
    # torch.testing.assert_close, so a mismatch is raised from inside it.
    _load_causal_conv1d_pto_example()._run_test(dtype_name, getattr(torch, dtype_name))
