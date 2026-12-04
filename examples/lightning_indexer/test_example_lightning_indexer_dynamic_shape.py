import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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


def _load_lightning_indexer_dynamic_shape_example() -> ModuleType:
    source = Path(__file__).with_name("example_lightning_indexer_dynamic_shape.py")
    spec = importlib.util.spec_from_file_location("_lightning_indexer_dynamic_shape_example_for_test", source)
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


def test_lightning_indexer_dynamic_shape_accuracy(restore_cache_switch, capsys) -> None:
    # test_indexer() compiles the kernel with symbolic batch and sequence
    # lengths, compares the top-k indices with index_golden and decides pass or
    # fail by the share of matching indices (more than 0.99), but it reports the
    # verdict only by printing "Test passed!" or "Test failed! ..." and returns
    # normally either way. Its own verdict is therefore read from the output and
    # asserted here.
    _load_lightning_indexer_dynamic_shape_example().test_indexer()

    output = capsys.readouterr().out
    assert "Test passed!" in output, output[-2000:]
