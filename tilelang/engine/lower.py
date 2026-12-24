# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""The compiler for TL programs."""

from __future__ import annotations


import os
import os.path as osp
from typing import Callable
import tilelang.transform
from tilelang import tvm as tvm
from tvm import tir
from tvm.ir import CallingConv
from tvm.target import Target
from tilelang.contrib import hipcc, nvcc
from tilelang.engine.param import KernelParam, CompiledArtifact
from tilelang.utils.target import determine_target  # noqa: F401
from tilelang.engine.phase import (
    LowerAndLegalize,
    OptimizeForTarget,
)


def is_cpu_device_backend(target: Target):
    return target.kind.name == "c"


def has_device_kernel_launch(attrs) -> bool:
    """Check if the attributes indicate a device kernel launch."""
    return bool(attrs and "calling_conv" in attrs and attrs["calling_conv"] == CallingConv.DEVICE_KERNEL_LAUNCH)


def is_device_call_c_device(func: tir.PrimFunc):
    attrs = func.attrs

    # Check if it's a C target
    if "target" in attrs and attrs["target"].kind.name == "c":
        return True

    return has_device_kernel_launch(attrs)


def is_device_call(func: tir.PrimFunc):
    return has_device_kernel_launch(func.attrs)


def get_device_call(is_device_c: bool = False) -> Callable[[tir.PrimFunc], bool]:
    return is_device_call_c_device if is_device_c else is_device_call


def get_host_call(is_device_c: bool = False) -> Callable[[tir.PrimFunc], bool]:
    return lambda func: not get_device_call(is_device_c)(func)


@tvm.register_func("tilelang_callback_cuda_compile", override=True)
def tilelang_callback_cuda_compile(code, target):
    project_root = osp.join(osp.dirname(__file__), "../..")
    if "TL_TEMPLATE_PATH" in os.environ:
        tl_template_path = os.environ["TL_TEMPLATE_PATH"]
    else:
        tl_template_path = osp.abspath(osp.join(project_root, "src"))
    # TODO(lei): this indeed should be renamed into
    # TL_CUTLASS_INCLUDE_PATH in the future
    if "TL_CUTLASS_PATH" in os.environ:
        cutlass_path = os.environ["TL_CUTLASS_PATH"]
    else:
        cutlass_path = osp.abspath(osp.join(project_root, "3rdparty/cutlass/include"))
    compute_version = "".join(nvcc.get_target_compute_version(target).split("."))

    # special handle for Hopper
    if compute_version == "90":
        arch = ["-arch=sm_90a"]
        format = "cubin"
    else:
        arch = [f"-arch=sm_{compute_version}"]
        format = "cubin"

    # printing out number of registers
    debug_option = "--ptxas-options=--verbose,--register-usage-level=10,--warn-on-local-memory-usage"
    ptx = nvcc.compile_cuda(
        code,
        format,
        arch,
        options=[
            "-std=c++17",
            debug_option,
            "--use_fast_math",
            "-I" + tl_template_path,
            "-I" + cutlass_path,
        ],
        verbose=False,
    )

    return ptx


@tvm.register_func("tilelang_callback_hip_compile", override=True)
def tilelang_callback_hip_compile(code, target):
    project_root = osp.join(osp.dirname(__file__), "../..")
    tl_template_path = osp.abspath(osp.join(project_root, "src"))

    # TODO(lei): actually this indeed should be renamed into
    # TL_COMPOSABLE_KERNEL_INCLUDE_PATH in the future
    if "TL_COMPOSABLE_KERNEL_PATH" in os.environ:
        ck_path = os.environ["TL_COMPOSABLE_KERNEL_PATH"]
    else:
        ck_path = osp.abspath(osp.join(project_root, "3rdparty/composable_kernel/include"))

    hsaco = hipcc.compile_hip(
        code,
        target_format="hsaco",
        options=[
            "-std=c++17",
            "-I" + tl_template_path,
            "-I" + ck_path,
        ],
        verbose=False,
    )

    return hsaco


def extrac_params(func: tir.PrimFunc) -> list[KernelParam]:
    tensor_types = []
    for var in func.params:
        if var in func.buffer_map:
            tensor_types.append(KernelParam.from_buffer(func.buffer_map[var]))
        else:
            tensor_types.append(KernelParam.from_var(var))
    return tensor_types


def canon_target_host(target: str | Target, target_host: str | Target | None):
    if not target_host:
        target_host = "llvm" if tvm.runtime.enabled("llvm") else "stackvm"

    return target_host


def host_codegen(host_mod: tvm.IRModule, target_host: Target) -> tvm.IRModule:
    host_mod = tir.transform.BindTarget(target_host)(host_mod)
    host_mod = tir.transform.FP8StorageLegalize()(host_mod)
    host_mod = tir.transform.BF16StorageLegalize()(host_mod)
    host_mod = tir.transform.LowerTVMBuiltin()(host_mod)
    host_mod = tir.transform.LowerCustomDatatypes()(host_mod)
    host_mod = tir.transform.LowerIntrin()(host_mod)
    host_mod = tilelang.transform.LowerDeviceStorageAccessInfo()(host_mod)
    host_mod = tir.transform.CombineContextCall()(host_mod)
    if target_host.kind.name == "llvm":
        host_mod = tvm._ffi.get_global_func("target.build.llvm")(host_mod, target_host)
    elif target_host.kind.name == "c":
        host_mod = tvm._ffi.get_global_func("target.build.c")(host_mod, target_host)
    else:
        raise ValueError(f"Target host {target_host.kind.name} is not supported")
    return host_mod


def device_codegen(device_mod: tvm.IRModule, target: Target, platform: str) -> tvm.IRModule:
    managed_vector_mask = target.model in {"ascendc", "auto"} and platform in {"A2", "A3"}
    if not managed_vector_mask:
        device_mod = tir.transform.Simplify()(device_mod)

    if target.model == "ascendc" or target.model == "auto":
        device_mod = tvm._ffi.get_global_func("target.build.tilelang_ascend")(device_mod, target, platform)
    elif target.model == "pto":
        device_mod = tvm._ffi.get_global_func("target.build.tilelang_ascend_pto")(device_mod, target, platform)
    else:
        print(target.kind.name)
        raise ValueError(f"Target {target.kind.name} is not supported")

    return device_mod


def device_codegen_without_compile(device_mod: tvm.IRModule, target: Target) -> tvm.IRModule:
    device_mod = tilelang.transform.LowerDeviceStorageAccessInfo()(device_mod)
    device_mod = tir.transform.LowerIntrin()(device_mod)
    device_mod = tir.transform.Simplify()(device_mod)
    if target.kind.name == "cuda":
        device_mod = tvm._ffi.get_global_func("target.build.tilelang_cuda_without_compile")(device_mod, target)
    elif target.kind.name == "hip":
        device_mod = tvm._ffi.get_global_func("target.build.tilelang_hip_without_compile")(device_mod, target)
    elif target.kind.name == "c":
        device_mod = tvm._ffi.get_global_func("target.build.tilelang_cpp")(device_mod, target)
    elif target.kind.name == "llvm":
        device_mod = tvm._ffi.get_global_func("target.build.llvm")(device_mod, target)
    elif target.kind.name == "webgpu":
        device_mod = tvm._ffi.get_global_func("target.build.tilelang_webgpu")(device_mod, target)
    else:
        raise ValueError(f"Target {target.kind.name} is not supported")

    return device_mod


def _validate_pto_round_count(mod: tvm.IRModule, model: str) -> tvm.IRModule:
    """Reject partial-count PTO round calls before vid reduction.

    PTO lowers round through one full-tile same-dtype TCVT with no scalar count
    operand, so the count must equal the selected destination region extent.
    AscendVidReduction later halves both the whole-buffer access extents and a
    matching count under threads=2; checking them here, on the logical
    pre-split values, keeps the comparison meaningful and prevents a partial
    count that happens to coincide with the split extent (e.g. 32 of a
    64-element tile) from passing the post-split backend check. Dynamic
    extents are left to the backend's own check. Provably-full symbolic
    counts are replaced by the literal extent so the vid split and the
    codegen see a static value.
    """
    if model != "pto":
        return mod

    round_op = tir.op.Op.get("tl.ascend_round")
    access_ptr_op = tir.op.Op.get("tir.tvm_access_ptr")

    def access_extent(expr):
        if not isinstance(expr, tir.Call) or expr.op != access_ptr_op:
            return None
        if len(expr.args) < 4:
            return None
        return expr.args[3]

    # First collect the round calls and the external bindings (LetStmt / For)
    # in one pass; the analyzer bindings run only when at least one round
    # exists so round-free PTO kernels pay nothing beyond the walk itself.
    offenders = []
    bindings = []

    def visit(node):
        if isinstance(node, tir.LetStmt):
            bindings.append((node.var, node.value))
            return
        if isinstance(node, tir.For):
            bindings.append(
                (
                    node.loop_var,
                    tvm.ir.Range.from_min_extent(node.min, node.extent),
                )
            )
            return
        if isinstance(node, tir.Call) and node.op == round_op:
            offenders.append(node)

    for _, func in mod.functions_items():
        tir.stmt_functor.post_order_visit(func.body, visit)

    if not offenders:
        return mod

    analyzer = tvm.arith.Analyzer()
    for var, value in bindings:
        analyzer.bind(var, value)
    rewrite_exprs = {}

    for call in offenders:
        dst_extent = access_extent(call.args[0])
        if dst_extent is None:
            continue
        # The optional explicit-tmp layout is [dst, src, tmp, count]; the
        # plain layout (and the auto-workspace form at this stage, before
        # InjectTmpBuffer) is [dst, src, count].
        arg2_is_tmp = isinstance(call.args[2], tir.Call) and call.args[2].op == access_ptr_op
        count = call.args[3] if arg2_is_tmp else call.args[2]
        # Constant-fold both sides first: a count built from an unevaluated
        # expression (T.Add(16, 16)) must not dodge the check by failing the
        # IntImm isinstance test here and folding only after the vid split.
        count_folded = analyzer.simplify(count)
        extent_folded = analyzer.simplify(dst_extent)
        count_int = int(count_folded) if isinstance(count_folded, tir.IntImm) else None
        extent_int = int(extent_folded) if isinstance(extent_folded, tir.IntImm) else None
        if count_int is not None and extent_int is not None:
            if count_int != extent_int:
                raise ValueError(
                    "PTO round requires count == destination tile extent "
                    f"({extent_int}), got {count_int}: a single TCVT always "
                    "processes the full tile. Use a destination slice or the "
                    "ascendc backend for partial-count round."
                )
            # The analyzer folded the symbolic count to the full extent (e.g.
            # a let-bound n or a loop expression 64 - i); materialize the
            # literal so the vid split and the codegen see a static value.
            if not isinstance(count, tir.IntImm):
                rewrite_exprs[count] = extent_int
            continue
        # A symbolic count must not outlive the loop-variable reasoning: with
        # the For ranges bound, prove whether the count can ever differ from
        # the region extent and reject the provable partials. A provably-full
        # symbolic count becomes the literal extent so the vid split and the
        # codegen see a static value instead of the unevaluated expression.
        if extent_int is not None:
            if analyzer.can_prove(count != dst_extent):
                raise ValueError(
                    "PTO round requires count == destination tile extent "
                    f"({extent_int}): the count expression is provably "
                    "unequal. A single TCVT always processes the full tile. "
                    "Use a destination slice or the ascendc backend for "
                    "partial-count round."
                )
            if not isinstance(count, tir.IntImm) and analyzer.can_prove(count == dst_extent):
                rewrite_exprs[count] = extent_int

    if rewrite_exprs:

        def preorder(node):
            if isinstance(node, tir.Call) and node.op == round_op:
                arg2_is_tmp = isinstance(node.args[2], tir.Call) and node.args[2].op == access_ptr_op
                idx = 3 if arg2_is_tmp else 2
                value = rewrite_exprs.get(node.args[idx])
                if value is not None:
                    new_args = list(node.args)
                    new_args[idx] = tir.IntImm("int32", value)
                    return tir.Call(node.dtype, node.op, new_args, span=node.span)
            return None

        # Clone the module so attrs / type_definitions / global_infos /
        # source maps survive, and only replace the functions whose body
        # actually changed; the untouched functions keep their identity and
        # their PrimFunc span.
        new_mod = mod.clone()
        for gvar, func in mod.functions_items():
            new_body = tir.stmt_functor.ir_transform(func.body, preorder, None)
            if not new_body.same_as(func.body):
                new_mod[gvar] = func.with_body(new_body, span=func.span)
        mod = new_mod

    return mod


def _validate_bitwise_xor_dtypes(mod: tvm.IRModule, model: str, platform: str) -> None:
    """Reject int32/uint32 XOR operands on targets/configs where they fail.

    int32/uint32 are usable only on PTO A5 (the ``a5/TXor.hpp`` static assert
    accepts them). AscendC and PTO A2/A3 reject them in the backend; PTO A5
    accepts them at the instruction level but crashes OptimizeForTarget when
    ``tl.ascend_memory_planning`` is enabled. Enforce this here — before
    OptimizeForTarget — so unsupported combinations fail with a clear diagnostic
    instead of crashing or relying on the backend compile failure. This also
    covers calls that bypass the public ``bitwise_xor`` front-end.
    """
    memory_planning = bool(tilelang.transform.get_pass_context().config.get("tl.ascend_memory_planning", False))
    # int32/uint32 are only permitted on PTO A5 with memory planning disabled.
    allow_int32 = model == "pto" and platform == "A5" and not memory_planning

    xor_op = tir.op.Op.get("tl.ascend_bitwise_xor")
    access_ptr_op = tir.op.Op.get("tir.tvm_access_ptr")

    def element_dtype(expr):
        if not isinstance(expr, tir.Call) or expr.op != access_ptr_op:
            return None
        if not expr.args or not isinstance(expr.args[0], tir.Call):
            return None
        return str(expr.args[0].dtype).split("x")[0]

    offenders = []

    def visit(node):
        if isinstance(node, tir.Call) and node.op == xor_op:
            offenders.append(node)

    for _, func in mod.functions_items():
        tir.stmt_functor.post_order_visit(func.body, visit)

    for call in offenders:
        for i in range(3):  # dst, src0, src1
            dtype = element_dtype(call.args[i])
            if dtype in ("int32", "uint32") and not allow_int32:
                raise ValueError(
                    "tilelang.language.bitwise_xor: unsupported operand dtype "
                    f"(int32/uint32) on target {model}/{platform}; "
                    "int32/uint32 are only supported on PTO A5 with "
                    "tl.ascend_memory_planning disabled."
                )


def lower(
    func_or_mod: tir.PrimFunc | tvm.IRModule,
    target: str | Target = "auto",
    target_host: str | Target | None = None,
    platform: str = "auto",
    runtime_only=False,
    enable_host_codegen=False,
    enable_device_compile=False,
) -> CompiledArtifact:
    """
    enable_host_codegen: whether to enable host codegen, default is False, as we have our
    own host codegen implementation in jit.
    enable_device_compile: whether to enable device codegen, default is False, as we have our
    own device codegen implementation in jit.
    """

    from tilelang.utils.target import determine_platform

    platform = determine_platform(platform)

    mod = func_or_mod
    params = None
    if isinstance(func_or_mod, tir.PrimFunc):
        func = func_or_mod
        params = extrac_params(func) if not runtime_only else None
        mod = tvm.IRModule({func.attrs["global_symbol"]: func})

    # Inject platform into PrimFunc attrs for TIR pass access
    for gvar, f in mod.functions_items():
        mod[gvar] = f.with_attr("npu_platform", platform)

    target = tvm.target.Target({"kind": "llvm", "model": target})

    # Target-aware dtype validation must run before OptimizeForTarget, where
    # unsupported combinations could otherwise reach the backend compile path.
    _validate_bitwise_xor_dtypes(mod, target.model, platform)
    # PTO round count validation must run before AscendVidReduction halves the
    # extents and a matching count, so the check compares logical values.
    mod = _validate_pto_round_count(mod, target.model)

    # Phase 1: Lower and legalize the IR
    mod = LowerAndLegalize(mod, target)

    # Phase 2: Optimize the IR for the target
    mod = OptimizeForTarget(mod, target, platform)

    codegen_mod = device_codegen(mod, target, platform)

    func = mod.functions_items()[0][1]
    params = extrac_params(func)

    return CompiledArtifact(None, mod, params, codegen_mod.get_source())
