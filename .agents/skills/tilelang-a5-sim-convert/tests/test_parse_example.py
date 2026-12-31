"""CPU regression tests. Execute only these reviewed fixtures and two repository examples."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

SKILL = Path(__file__).resolve().parents[1]
PARSER = SKILL / "scripts" / "parse_example.py"
ROOT = SKILL.parents[2]

# No TVM or devices: collect the real Python factory's T.Tensor annotations.
# Executing a JIT wrapper would compile the kernel instead of returning a PrimFunc.
TILELANG = """
from functools import wraps
from types import SimpleNamespace

class PrimFunc:
    def __init__(self, fn):
        self.buffer_map = fn.__annotations__
        self.params = list(self.buffer_map)

tvm = SimpleNamespace(tir=SimpleNamespace(PrimFunc=PrimFunc))
cache = SimpleNamespace(clear_cache=lambda: None)

def jit(fn=None, **options):
    if fn is None:
        impl = SimpleNamespace()
        def decorate(func):
            impl.func = func
            wrapper = jit(func)
            wrapper.__jit_impl__ = impl
            return wrapper
        return decorate
    @wraps(fn)
    def wrapper(*args, **kwargs):
        raise AssertionError("unexpected compilation")
    return wrapper
"""
LANGUAGE = """
from . import PrimFunc as prim_func

class Tensor:
    def __init__(self, shape, dtype):
        self.shape = shape
        # Simulate TVM's normalization of the "float" alias.
        self.dtype = "float32" if dtype == "float" else dtype
"""
PRELUDE = """
from tilelang import jit as build
from tilelang.language import prim_func, Tensor
"""


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    package = tmp_path / "tilelang"
    package.mkdir()
    (package / "__init__.py").write_text(TILELANG, encoding="utf-8")
    (package / "language.py").write_text(LANGUAGE, encoding="utf-8")
    (tmp_path / "torch.py").write_text(
        "class Tensor: pass\nclass nn:\n    class Module: pass\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(tmp_path / "user-cache"))
    return tmp_path / "trusted example.py"


def run(script: Path, source: str = "") -> subprocess.CompletedProcess:
    if source:
        script.write_text(textwrap.dedent(source), encoding="utf-8")
    return subprocess.run([sys.executable, str(PARSER), str(script)],
                          capture_output=True,
                          timeout=15,
                          text=True,
                          encoding="utf-8",
                          check=False)


def metadata(proc: subprocess.CompletedProcess) -> dict:
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.parametrize("example,name,dtype", [
    ("elementwise/elementwise_add.py", "vec_add", "float32"),
    ("gemm/example_gemm.py", "matmul", "float16"),
])
def test_repository_sources(script: Path, example: str, name: str, dtype: str) -> None:
    path = ROOT / "examples" / example
    result = metadata(run(path))
    assert result == {
        "script_path": str(path),
        "kernel_name": name,
        "original_lines": len(path.read_text(encoding="utf-8").splitlines()),
        "num_buffers": 3,
        "buffers": [{
            "shape": [1024, 1024],
            "dtype": dtype
        }] * 3,
    }


def test_concrete_call_and_output(script: Path) -> None:
    proc = run(
        script, PRELUDE + """
import os, sys
print("noise")
os.write(1, b"native stdout")
os.write(2, b"native stderr")
assert len(sys.argv) == 1
assert os.environ["TILELANG_CACHE_DIR"] != os.path.join(os.path.dirname(__file__), "user-cache")
M = 999

@build()
def unused():
    raise RuntimeError("wrong factory")

@build
def arbitrary(M, /, N=7, *, dtype="float"):
    @prim_func
    def inner(A: Tensor((M, N), dtype)): pass
    return inner

calls = []
def dimension():
    assert not calls
    calls.append(1)
    return 13

result = arbitrary(dimension(), dtype="int8")
raise RuntimeError("device tail ran")
""")
    result = metadata(proc)
    assert result["kernel_name"] == "arbitrary"
    assert result["buffers"] == [{"shape": [13, 7], "dtype": "int8"}]
    assert "trusted" in proc.stderr and "executes" in proc.stderr
    assert "native stderr" not in proc.stderr


@pytest.mark.parametrize("call", ["", "result = custom(16, height=31)"])
def test_module_values_and_defaults(script: Path, call: str) -> None:
    result = metadata(
        run(
            script, PRELUDE + """
width = 16
@build
def custom(width, *, height=31):
    @prim_func
    def inner(A: Tensor((height, width), "int32")): pass
    return inner
""" + call))
    assert result["buffers"] == [{"shape": [31, 16], "dtype": "int32"}]


@pytest.mark.parametrize("body,stage,error", [
    ("raise ImportError('dependency missing')", "import", "ImportError: dependency missing"),
    ("import io, sys\nsys.stderr = io.StringIO()\nraise ImportError('hidden')", "import",
     "ImportError: hidden"),
    ("@build\ndef strange(a, b): pass\nstrange(1)", "strange", "argument 'b'"),
    ("@build\ndef strange(a): pass\nstrange(unset)", "binding", "NameError: name 'unset'"),
    ("@build\ndef strange(x=2): raise ValueError('bad tile')", "factory call",
     "ValueError: bad tile"),
    ("@build\ndef strange(): pass\nstrange(1)", "binding", "TypeError: too many positional"),
    ("os._exit(17)", "worker", "17"),
])
def test_failures(script: Path, body: str, stage: str, error: str) -> None:
    proc = run(script, PRELUDE + "\nimport os\n" + body)
    assert proc.returncode != 0
    assert not proc.stdout
    assert stage in proc.stderr and error in proc.stderr
    assert "No kernel found" not in proc.stderr


def test_shared_jit_decorator(script: Path) -> None:
    result = metadata(
        run(
            script, PRELUDE + """
shared = build(out_idx=[0])
@shared
def first(n):
    @prim_func
    def inner(A: Tensor((n, 2), "float16")): pass
    return inner
@shared
def second(n):
    @prim_func
    def inner(A: Tensor((n, 9), "float16")): pass
    return inner
kernel = first(7)
"""))
    assert result["kernel_name"] == "first"
    assert result["buffers"] == [{"shape": [7, 2], "dtype": "float16"}]


@pytest.mark.parametrize("use", [
    'if __name__ == "__main__": kernel = scale(64)',
    "container = [scale(64)]",
])
def test_nested_factory_call(script: Path, use: str) -> None:
    proc = run(
        script, PRELUDE + """
@build
def scale(n=8):
    @prim_func
    def inner(A: Tensor((n,), "int32")): pass
    return inner
""" + use)
    assert proc.returncode != 0
    assert not proc.stdout
    assert "direct module-level call to scale" in proc.stderr


def test_autotuner_is_not_invoked(script: Path) -> None:
    proc = run(
        script, PRELUDE + """
from types import SimpleNamespace
class Tuner:
    def __init__(self, wrapper):
        self.jit_impl = SimpleNamespace(func=wrapper.__wrapped__)
    def __call__(self, *args, **kwargs):
        raise AssertionError("unexpected tuning")
@Tuner
@build
def tuned(size, block):
    raise AssertionError("unbound factory")
kernel = tuned(13)
""")
    assert proc.returncode != 0
    assert "binding factory tuned" in proc.stderr and "argument 'block'" in proc.stderr


def test_legacy_prim_func(script: Path) -> None:
    result = metadata(
        run(script, PRELUDE + """
@prim_func
def direct(A: Tensor((3,), "int8")): pass
"""))
    assert result["kernel_name"] == "direct"


def test_legacy_make_kernel(script: Path) -> None:
    result = metadata(
        run(
            script, PRELUDE + """
def make_kernel():
    @prim_func
    def inner(A: Tensor((3,), "int8")): pass
    return inner
"""))
    assert result["kernel_name"] == "make_kernel"


def test_unrelated_jit(script: Path) -> None:
    result = metadata(
        run(
            script, PRELUDE + """
import tilelang as tl
from types import SimpleNamespace
other = SimpleNamespace(jit=lambda fn: fn)
@other.jit
def helper():
    return 5
size = helper()
configured = tl.jit(out_idx=[0])
@configured
def local(n, *, block):
    @prim_func
    def inner(A: Tensor((n, block), "float16")): pass
    return inner
source = local(size, __tune_params={"block": 3}).get_kernel_source()
"""))
    assert result["kernel_name"] == "local"
    assert result["buffers"][0]["shape"] == [5, 3]


def test_ambiguous_prim_funcs(script: Path) -> None:
    proc = run(
        script, PRELUDE + """
@prim_func
def helper(A: Tensor((1,), "int8")): pass
@prim_func
def kernel(A: Tensor((2,), "int8")): pass
""")
    assert proc.returncode != 0
    assert "Ambiguous PrimFuncs: helper, kernel" in proc.stderr


def test_no_unisolated_cli(script: Path) -> None:
    script.write_text("print('target executed')", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable,
         str(PARSER), "--worker",
         str(script),
         str(script.with_suffix(".json"))],
        capture_output=True,
        text=True,
        timeout=15,
        check=False)
    assert proc.returncode != 0
    assert not proc.stdout
    assert "usage:" in proc.stderr


@pytest.fixture
def parser():
    spec = importlib.util.spec_from_file_location("example_parser", PARSER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_process_isolation(script: Path, parser) -> None:
    saved = (sys.path.copy(), sys.argv.copy(), os.environ.copy())
    script.write_text(
        "import os\nos.environ['PARSER_LEAK'] = '1'\nraise ValueError('bad import')",
        encoding="utf-8")
    with pytest.raises(RuntimeError, match="bad import"):
        parser.parse(str(script))
    assert (sys.path, sys.argv, os.environ) == saved
    script.write_text(
        PRELUDE + """
import sys, os, torch
assert "PARSER_LEAK" not in os.environ
os.environ["PARSER_LEAK"] = "1"
sys.argv.append("extra")
sys.path.append("extra")
torch.Tensor.npu = None
@build
def isolated():
    @prim_func
    def inner(A: Tensor((9,), "int8")): pass
    return inner
""",
        encoding="utf-8")
    for _ in range(2):
        assert parser.parse(str(script))["kernel_name"] == "isolated"
        assert (sys.path, sys.argv, os.environ) == saved


def test_timeout(script: Path, parser) -> None:
    saved = (sys.path.copy(), sys.argv.copy(), os.environ.copy())
    script.write_text("import time\ntime.sleep(10)", encoding="utf-8")
    with pytest.raises(TimeoutError, match="timed out"):
        parser.parse(str(script), timeout=0.3)
    assert (sys.path, sys.argv, os.environ) == saved
