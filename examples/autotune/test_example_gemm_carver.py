import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def fresh_tuning(tmp_path):
    """Make the autotuner tune and validate every configuration on each run.

    The Example clears the kernel cache when it is imported. Against the shared
    directory that would delete kernels the other operator tests in the same
    Pytest invocation are compiling into, so the case gets its own directory.
    The autotuner, however, keeps its results under the original cache root,
    which that clear then no longer reaches; with caching on, a result left
    there by an earlier run would be loaded instead of tuning, and no
    configuration would be checked against ref_prog. Caching is therefore off
    for the duration of the case, and both settings are restored afterwards.
    """
    import tilelang
    import tilelang.cache

    previous_dir = tilelang.cache.get_cache_dir()
    was_enabled = tilelang.is_cache_enabled()
    tilelang.cache.set_cache_dir(str(tmp_path))
    tilelang.disable_cache()
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous_dir))
        if was_enabled:
            tilelang.enable_cache()


def _load_gemm_carver_example() -> ModuleType:
    source = Path(__file__).with_name("example_gemm_carver.py")
    spec = importlib.util.spec_from_file_location("_gemm_carver_example_for_test", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load example module: {source}")

    module = importlib.util.module_from_spec(spec)
    original_argv = sys.argv
    try:
        # The example parses its shape at import time; hide Pytest's arguments
        # so it takes its own defaults.
        sys.argv = [str(source)]
        spec.loader.exec_module(module)
    finally:
        sys.argv = original_argv

    return module


def test_gemm_carver_accuracy(fresh_tuning) -> None:
    # This example has no main guard: at module level it asks carver for up to
    # 20 tile configurations for the Ascend target and tunes the GEMM over them.
    # As part of tuning each one is checked against ref_prog (A @ B), allowing
    # at most 1% of elements outside atol/rtol 1e-2, and one that fails is
    # dropped. If none passes, the autotuner raises a RuntimeError, which is
    # what fails this test.
    example = _load_gemm_carver_example()
    assert example.func.get_tuner_result()["config"], "the autotuner selected no configuration"
