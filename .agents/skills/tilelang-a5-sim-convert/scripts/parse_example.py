#!/usr/bin/env python3
"""Extract A5 kernel metadata from a reviewed, trusted TileLang script.

Usage: python parse_example.py <script_path>
This executes Python in a disposable process. It is not a sandbox.
"""

import argparse
import ast
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tokenize

WARNING = ("Warning: this parser executes the target Python file. "
           "Use only reviewed, trusted scripts. Not a sandbox.")


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return f"{target.value.id}.{target.attr}"
    return ""


def _plan(tree: ast.Module) -> tuple:
    """Prefer the first direct module-level call over a definition-only fallback."""
    jit_names = set()
    factories = []

    def is_factory_call(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
                node.func.id in factories)

    for index, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name in ("tilelang", "tilelang.jit"):
                    jit_names.add(f"{alias.asname or 'tilelang'}.jit")
        if isinstance(stmt, ast.ImportFrom) and stmt.module in ("tilelang", "tilelang.jit"):
            jit_names.update(a.asname or a.name for a in stmt.names if a.name == "jit")
        if isinstance(stmt, ast.FunctionDef) and any(
                _decorator_name(d) in jit_names for d in stmt.decorator_list):
            factories.append(stmt.name)
        call = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)) else None
        if isinstance(stmt, ast.Assign) and _decorator_name(call) in jit_names:
            jit_names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        # A direct call can also be the receiver of a method such as get_kernel_source.
        while isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            call = call.func.value
        direct = call if is_factory_call(call) else None
        # A nested call may compile during setup or silently fall back to wrong defaults.
        if factories and not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(direct or stmt):
                if node is not direct and is_factory_call(node):
                    raise ValueError(f"Use a direct module-level call to {node.func.id} "
                                     f"(line {node.lineno})")
        if direct is not None:
            # Keep imports, argparse, definitions and argument setup, but do not
            # compile the JIT kernel or run the example's device/validation tail.
            tree.body = tree.body[:index]
            return call.func.id, call
    if len(factories) > 1:
        raise ValueError(f"Ambiguous factories without a direct call: {', '.join(factories)}")
    return (factories[0] if factories else None), None


def _bind(factory, call, scope: dict, filename: str) -> inspect.BoundArguments:
    """Let Python evaluate the original arguments exactly once without invoking the JIT."""
    signature = inspect.signature(factory)
    if call is None:
        bound = signature.bind_partial()
    else:
        expr = compile(ast.Expression(call), filename, "eval", dont_inherit=True)

        def bind(*args, **kwargs):
            # Mirror the keyword expansion in _JitImplementation.wrapper.
            tuning = kwargs.pop("__tune_params", {})
            return signature.bind_partial(*args, **kwargs, **tuning)

        bound = eval(expr, scope, {call.func.id: bind})

    for name, param in signature.parameters.items():
        if name in bound.arguments or param.default is not param.empty:
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if name not in scope or inspect.ismodule(scope[name]) or callable(scope[name]):
            raise TypeError(f"Missing required factory argument '{name}'")
        bound.arguments[name] = scope[name]
    return bound


def _legacy_kernel(scope: dict) -> tuple:
    """Also accept an already-built PrimFunc or the legacy undecorated make_kernel()."""
    if callable(scope.get("make_kernel")):
        return "make_kernel", scope["make_kernel"]()
    tilelang = sys.modules.get("tilelang")
    if tilelang is not None:
        kernels = [
            (name, obj) for name, obj in scope.items() if isinstance(obj, tilelang.tvm.tir.PrimFunc)
        ]
        if len(kernels) == 1:
            return kernels[0]
        if kernels:
            raise ValueError("Ambiguous PrimFuncs: " + ", ".join(name for name, _ in kernels))
    raise ValueError("Expected a @tilelang.jit factory or a PrimFunc")


def _metadata(kernel, name: str, script: Path, lines: int) -> dict:
    buffers = []
    for param in kernel.params:
        buf = kernel.buffer_map.get(param)
        if buf is not None:
            buffers.append({"shape": [int(s) for s in buf.shape], "dtype": str(buf.dtype)})
    return {
        "script_path": str(script),
        "kernel_name": name,
        "buffers": buffers,
        "num_buffers": len(buffers),
        "original_lines": lines,
    }


def _worker(script: Path, output: Path) -> None:
    stage = "discovery"
    try:
        with tokenize.open(script) as stream:
            source = stream.read()
        filename = str(script)
        tree = ast.parse(source, filename)
        name, call = _plan(tree)

        stage = "import"
        sys.path.insert(0, str(script.parent))
        sys.argv = [filename]
        spec = importlib.util.spec_from_file_location("_target", script)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        scope = vars(module)
        exec(compile(tree, filename, "exec", dont_inherit=True), scope)

        if name:
            stage = f"binding factory {name}"
            # Never call the JIT wrapper or an outer AutoTuneImpl. Both compile kernels.
            wrapper = scope[name]
            # A shared JIT decorator's .func tracks only the last factory. Each
            # wrapper keeps its own original function. Tuners expose jit_impl.
            tuner_impl = getattr(wrapper, "jit_impl", None)
            factory = getattr(tuner_impl, "func", None) or getattr(wrapper, "__wrapped__", None)
            if factory is None:
                factory = getattr(getattr(wrapper, "__jit_impl__", None), "func", None)
            if not callable(factory):
                raise TypeError("Cannot access the original TileLang factory")
            bound = _bind(factory, call, scope, filename)
            stage = f"factory call {name}"
            kernel = factory(*bound.args, **bound.kwargs)
        else:
            stage = "factory discovery or legacy call"
            name, kernel = _legacy_kernel(scope)

        stage = f"metadata for {name}"
        result = _metadata(kernel, name, script, len(source.splitlines()))
    except BaseException as exc:
        # Target code can redirect stderr or print after failure in an atexit handler.
        result = {"error": f"{stage} failed: {type(exc).__name__}: {exc}"}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream)


def parse(script_path: str, *, timeout: float = 120) -> dict:
    """Run a trusted script in a fresh interpreter and return its kernel metadata."""
    script = os.path.abspath(script_path)
    print(WARNING, file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        output = root / "result.json"
        # Some examples clear the on-disk kernel cache during import.
        env = dict(os.environ, TILELANG_CACHE_DIR=str(root / "cache"), PYTHONIOENCODING="utf-8")
        # Keep the worker private. Pass paths as data, never as Python source. Remove
        # the extra cwd entry added by -c so imports match running the parser by path.
        bootstrap = ("import runpy, sys\n"
                     "from pathlib import Path\n"
                     "if sys.path[:1] == ['']: sys.path.pop(0)\n"
                     "runpy.run_path(sys.argv[1])['_worker'](Path(sys.argv[2]), Path(sys.argv[3]))")
        command = [sys.executable, "-c", bootstrap, os.path.abspath(__file__), script, str(output)]
        with (root / "stdout").open("wb") as stdout, (root / "stderr").open("w+b") as stderr:
            try:
                proc = subprocess.run(
                    command,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=timeout,
                    check=False)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"Parser worker timed out after {timeout}s: {script}") from exc
            if proc.returncode or not output.is_file():
                stderr.seek(max(0, stderr.tell() - 8192))
                detail = stderr.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Parser worker exited with code {proc.returncode}: {detail}")
        result = json.loads(output.read_text(encoding="utf-8"))
        if "error" in result:
            raise RuntimeError(result["error"])
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script_path")
    try:
        print(json.dumps(parse(parser.parse_args().script_path), indent=2))
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
