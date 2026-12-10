"""A3 regressions for the explicit CATLASS copy paths."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T


def _compile(func, *, auto_sync=True, target="ascendc"):
    return tilelang.compile(func, target=target, out_idx=[], pass_configs={tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: auto_sync})


def test_faq_interleaved_heads():
    @T.prim_func
    def main(q: T.Tensor((32, 16, 128), "float16"), key: T.Tensor((128, 64), "float16"), out: T.Tensor((128, 64), "float32")):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            q_l1 = T.alloc_L1((128, 128), "float16")
            k_l1 = T.alloc_L1((128, 64), "float16")
            acc = T.alloc_L0C((128, 64), "float32")
            with T.Scope("C"):
                T.evaluate(
                    T.call_extern(
                        "handle",
                        "tl::ascend::copy_gm_to_l1_faq<half,128,128,32,4,2048>",
                        q.access_ptr("r", offset=4 * 128),
                        q_l1.access_ptr("w"),
                    )
                )
                T.copy(key, k_l1)
                T.gemm_v0(q_l1, k_l1, acc, init=True)
                T.copy(acc, out)

    kernel = _compile(main)
    rng = torch.Generator().manual_seed(471)
    q = torch.randint(-3, 4, (32, 16, 128), generator=rng).half()
    key = torch.randint(-2, 3, (128, 64), generator=rng).half()
    expected = q[:, 4:8].transpose(0, 1).reshape(128, 128).float() @ key.float()
    out = torch.empty_like(expected, device="npu")
    kernel(q.npu(), key.npu(), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def _fixpipe(n, k, scale=None, *, explicit_event=False, manual_sync=False):
    m, block_k = 16, 32
    channel = scale is None
    count = 2 if channel else 1
    symbol = f"tl::ascend::copy_l0c_to_gm_per_{'channel' if channel else 'tensor'}_fp16<{m},{n}>"

    @T.prim_func
    def main(
        a: T.Tensor((m, k), "int8"),
        b: T.Tensor((k, n), "int8"),
        scales: T.Tensor((count * n,), "uint64"),
        out: T.Tensor((count * m, n), "float16"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            a_l1 = T.alloc_L1((m, block_k), "int8")
            b_l1 = T.alloc_L1((block_k, n), "int8")
            acc = T.alloc_L0C((m, n), "int32")
            scale_l1 = T.alloc_L1((16, 2 * n // 16), "uint32")
            with T.Scope("C"):
                for tile in T.serial(count):
                    for bk in T.serial(k // block_k):
                        T.copy(a[0, bk * block_k], a_l1)
                        T.copy(b[bk * block_k, 0], b_l1)
                        if manual_sync:
                            T.barrier_all()
                        T.gemm_v0(a_l1, b_l1, acc, init=(bk == 0), kL0Size=block_k)
                        if manual_sync:
                            T.barrier_all()
                    if explicit_event:
                        T.set_flag("MTE2", "FIX", 7)
                    if channel:
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                symbol,
                                acc.access_ptr("r"),
                                out.access_ptr("w", offset=tile * m * n),
                                n,
                                scales.access_ptr("r", offset=tile * n),
                                scale_l1.access_ptr("rw"),
                            )
                        )
                    else:
                        T.evaluate(
                            T.call_extern(
                                "handle", symbol, acc.access_ptr("r"), out.access_ptr("w", offset=tile * m * n), n, T.float32(scale), k
                            )
                        )
                    if explicit_event:
                        T.wait_flag("MTE2", "FIX", 7)

    return main


def test_scalar_fixpipe_auto_sync():
    n, k, scale = 32, 1024, 2**-9
    kernel = _compile(_fixpipe(n, k, scale))
    assert "HardEvent::M_FIX" in kernel.get_kernel_source().split("::gemm_v0")[-1].split("::copy_l0c_to_gm_per_tensor_fp16")[0]
    a, b = (torch.full(shape, -128, dtype=torch.int8) for shape in ((16, k), (k, n)))
    out = torch.empty((16, n), dtype=torch.float16, device="npu")
    kernel(a.npu(), b.npu(), torch.zeros(n, dtype=torch.uint64).npu(), out)
    torch.testing.assert_close(out.cpu(), torch.full((16, n), 32768, dtype=torch.float16), rtol=0, atol=0)


@pytest.mark.parametrize("scale,reason", [(2**-8, "FP16 range"), (0.003, "positive power of two")])
def test_scalar_fixpipe_rejects_invalid_scale(scale, reason):
    with pytest.raises(Exception, match=reason):
        _compile(_fixpipe(32, 1024, scale))


@pytest.mark.parametrize("n,auto_sync", [(256, False), (288, True), (1024, True)])
def test_channel_fixpipe_reuses_staging(n, auto_sync):
    k = 32
    kernel = _compile(_fixpipe(n, k, explicit_event=True, manual_sync=not auto_sync), auto_sync=auto_sync)
    source = kernel.get_kernel_source()
    between = source.split("::copy_fixpipe_scale_to_l1")[1].split("::copy_l0c_to_gm_per_channel_fp16")[0]
    assert re.search(r"WaitFlag<AscendC::HardEvent::MTE2_FIX>\([0-6]\)", between)
    if auto_sync:
        assert "HardEvent::M_FIX" in source
    values = torch.tensor([0.0, -0.0, 2**-14, -(2**-9)], dtype=torch.float32)
    columns = torch.arange(n)
    scales = values[(columns + columns // 128) % len(values)]
    scales = torch.stack((scales, scales.flip((0,))))
    words = (scales.view(torch.int32).long() & 0xFFFFFFFF).view(torch.uint64).flatten()
    rng = torch.Generator().manual_seed(2048)
    a = torch.randint(-128, 128, (16, k), dtype=torch.int8, generator=rng)
    b = torch.randint(-128, 128, (k, n), dtype=torch.int8, generator=rng)
    expected = ((a.int() @ b.int()).float() * scales[:, None, :]).half().reshape(-1, n)
    out = torch.empty_like(expected, device="npu")
    kernel(a.npu(), b.npu(), words.npu(), out)
    assert torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))
