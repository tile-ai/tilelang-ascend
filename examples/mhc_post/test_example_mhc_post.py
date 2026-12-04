import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_mhc_post_example() -> ModuleType:
    source = Path(__file__).with_name("example_mhc_post.py")
    spec = importlib.util.spec_from_file_location("_mhc_post_example_for_test", source)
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


def test_mhc_post_accuracy(capsys) -> None:
    # test() runs the example's 22 cases (hc from 1 to 8, h from 100 to 7168,
    # up to 4096 tokens) and compares each against mhc_post_ref with
    # torch.testing.assert_close, but it catches a mismatch, prints FAILED and
    # carries on, and at the end prints "Kernel Output Match!" only if every
    # case passed. Its own verdict is therefore read from the output and
    # asserted here.
    _load_mhc_post_example().test()

    output = capsys.readouterr().out
    assert "Kernel Output Match!" in output, output[-2000:]
