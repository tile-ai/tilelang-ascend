"""FlashKDA performance benchmark: baseline vs optimized versions."""
import argparse
import math
import sys
import time

import torch

sys.path.insert(0, "/mnt/workspace/tilelang-ascend/examples/flash_kda")


def bench(name, fwd_fn, T, H, D=128, BT=16, n_warmup=3, n_repeat=10, seed=42):
    torch.manual_seed(seed)
    dev = torch.device("npu")
    q = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    k = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    v = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    g = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    beta = torch.randn(1, T, H).to(torch.bfloat16).to(dev)
    A_log = torch.rand(H, dtype=torch.float32).to(dev)
    dt_bias = torch.rand(H, D, dtype=torch.float32).to(dev)
    h0 = torch.randn(1, H, D, D).to(torch.bfloat16).to(dev)
    scale = 1.0 / math.sqrt(D)

    for _ in range(n_warmup):
        out, fs = fwd_fn(q, k, v, g, beta, scale, A_log, dt_bias, -5.0,
                         initial_state=h0)
    torch.npu.synchronize()

    times = []
    for _ in range(n_repeat):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        out, fs = fwd_fn(q, k, v, g, beta, scale, A_log, dt_bias, -5.0,
                         initial_state=h0)
        torch.npu.synchronize()
        times.append(time.perf_counter() - t0)

    avg = sum(times) / len(times)
    min_t = min(times)
    print(f"[{name}] T={T} H={H} D={D}: avg={avg*1000:.2f}ms  min={min_t*1000:.2f}ms  "
          f"throughput={T*H*2/(avg*1e9):.1f} GOPS(qk)")
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="flash_kda", help="module to import")
    parser.add_argument("--golden", action="store_true", help="also bench PyTorch golden")
    args = parser.parse_args()

    mod = __import__(args.module)
    fwd = mod.flash_kda_fwd

    for (T, H) in [(128, 2), (256, 4), (512, 8), (1024, 16), (2048, 32), (8192, 96)]:
        try:
            bench(f"{args.module}", fwd, T, H)
        except Exception as e:
            print(f"[{args.module}] T={T} H={H}: FAILED {e}")
            break


if __name__ == "__main__":
    main()


def bench_golden(T, H, D=128, n_warmup=1, n_repeat=3, seed=42):
    """PyTorch golden (torch_ref_npu) as performance baseline."""
    import torch_ref_npu as ref
    torch.manual_seed(seed)
    dev = torch.device("npu")
    q = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    k = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    v = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    g = torch.randn(1, T, H, D).to(torch.bfloat16).to(dev)
    beta = torch.randn(1, T, H).to(torch.bfloat16).to(dev)
    A_log = torch.rand(H, dtype=torch.float32).to(dev)
    dt_bias = torch.rand(H, D, dtype=torch.float32).to(dev)
    h0 = torch.randn(1, H, D, D).to(torch.bfloat16).to(dev)
    scale = 1.0 / math.sqrt(D)
    out_g = torch.empty_like(q)
    fs_g = torch.zeros_like(h0)

    for _ in range(n_warmup):
        ref.torch_ref(q, k, v, g, beta, scale, out_g, A_log, dt_bias, -5.0,
                      initial_state=h0, final_state=fs_g)
    torch.npu.synchronize()
    times = []
    for _ in range(n_repeat):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        ref.torch_ref(q, k, v, g, beta, scale, out_g, A_log, dt_bias, -5.0,
                      initial_state=h0, final_state=fs_g)
        torch.npu.synchronize()
        times.append(time.perf_counter() - t0)
    avg = sum(times) / len(times)
    print(f"[golden_pytorch] T={T} H={H} D={D}: avg={avg*1000:.2f}ms")
    return avg


if __name__ == "__main__":
    main()
    args = None
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument("--golden", action="store_true")
    _args, _ = _p.parse_known_args()
    if _args.golden:
        for (T, H) in [(128, 2), (512, 8), (1024, 16), (2048, 32), (8192, 96)]:
            try:
                bench_golden(T, H)
            except Exception as e:
                print(f"[golden_pytorch] T={T} H={H}: FAILED {e}")
                break
