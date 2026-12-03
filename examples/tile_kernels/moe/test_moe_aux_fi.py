import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def isolated_kernel_cache(tmp_path):
    """Give the case its own kernel cache directory.

    The Example clears the kernel cache when it is imported, and here that
    import happens inside every fork. Against the shared directory that would
    delete kernels the other operator tests in the same Pytest invocation are
    compiling into; against this one it deletes nothing anyone else holds.
    """
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def _load_moe_aux_fi_example() -> ModuleType:
    source = Path(__file__).with_name("moe_aux_fi.py")
    spec = importlib.util.spec_from_file_location("_moe_aux_fi_example_for_test", source)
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


def test_moe_aux_fi_accuracy(isolated_kernel_cache) -> None:
    # The example is written as Pytest cases (test_aux_fi, which checks against
    # aux_fi_ref with np.testing.assert_allclose), and its __main__ runs them
    # through pytest.main(), which is how the legacy runner has been executing
    # them. Registered here, they run in the operator Pytest session instead.
    # Its parameter set (24 cases at 4001 tokens without TK_FULL_TEST) comes
    # from the module itself, so the cases are run here in a loop rather than
    # copied into a parametrize list, and every failing one is reported.
    example = _load_moe_aux_fi_example()
    failed = []
    for params in example.generate_test_params(is_benchmark=False):
        try:
            example.test_aux_fi(params)
        except AssertionError as error:
            failed.append(f"{example.make_param_id(params)}: {error}")

    assert not failed, "aux_fi mismatches:\n" + "\n".join(failed)
