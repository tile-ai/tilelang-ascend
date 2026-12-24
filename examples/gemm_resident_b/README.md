# L1-Resident B-Panel INT8 GEMM (`examples/gemm_resident_b`)

This example demonstrates pinning a full `(K, block_N)` column panel of `B` in Cube L1 once per AI Core and reusing it across all `M` tiles while streaming `A` with multi-stage pipelining (`T.Pipelined(..., num_stages=3)`), addressing `tile-ai/tilelang-ascend#2075`.

## Key Pattern

1. **Per-core N-column assignment**: Launch `N // block_N` AI Cores so each core owns one column panel of `B` across the entire `K` dimension (`b_l1 = T.alloc_L1((K // block_K, block_K, block_N), "int8")`).
2. **Preload once, reuse across all M tiles**: Copy `B` from GM into `b_l1` once before the `M` loop, eliminating repeated `B` GM→L1 loads inside the `M × K` inner loop (verified in emitted kernel source on Ascend 910B4: `copy_gm_to_l1` sites drop from `6` in the pipelined baseline/fallback to `4` in the resident-B kernel).
3. **L1 budget fallback**: Ascend 910B (Atlas A2) provides 512 KB L1 per AI Core. With the default `384 KB` residency budget (reserving `128 KB` headroom for default `128×128` 3-stage pipelined `A_L1` tiles) and `block_N=128`, `int8` residency supports up to **`K <= 3072`** (`3072 × 128 × 1 B = 384 KB`). Whenever `K * block_N * elem_bytes` exceeds the budget (e.g., `K = 4096` -> `512 KB`), `make_resident_b_gemm` transparently falls back to the standard pipelined baseline.

## Usage

```bash
# Accuracy verification on both AscendC and PTO (exact bit-for-bit match vs CPU int32 golden)
python examples/gemm_resident_b/example_gemm_resident_b.py

# Cold-L2 ABBA benchmark on AscendC or PTO
python examples/gemm_resident_b/example_gemm_resident_b.py --target ascendc --bench --rounds 30
python examples/gemm_resident_b/example_gemm_resident_b.py --target pto --bench --rounds 30
```

## Real-Hardware Results (Ascend 910B4, CANN 9.2.1, Cold-L2 64 MB Flush, 30-Round ABBA)

| Backend | `(M, N, K)` | `B_L1` | Resident | `copy_gm_to_l1` Sites | Baseline (us) | Resident-B (us) | Speedup | Accuracy vs CPU `int32` |
|---|---|---:|---|---:|---:|---:|---:|---|
| `ascendc` | `(1024, 2048, 2048)` | 256 KB | `True` | 4 | 233.92 | 209.09 | **1.119x** | Bit-exact (`torch.equal`) |
| `ascendc` | `(2048, 2048, 2048)` | 256 KB | `True` | 4 | 380.45 | 336.92 | **1.129x** | Bit-exact (`torch.equal`) |
| `ascendc` | `(4096, 2048, 2048)` | 256 KB | `True` | 4 | 663.44 | 588.28 | **1.128x** | Bit-exact (`torch.equal`) |
| `ascendc` | `(1024, 2048, 4096)` | 512 KB | `False` (fallback) | 6 | 362.21 | 362.15 | 1.000x | Bit-exact (`torch.equal`) |
| `pto` | `(1024, 2048, 2048)` | 256 KB | `True` | 4 | 245.57 | 220.83 | **1.112x** | Bit-exact (`torch.equal`) |
| `pto` | `(2048, 2048, 2048)` | 256 KB | `True` | 4 | 381.44 | 336.48 | **1.134x** | Bit-exact (`torch.equal`) |
| `pto` | `(4096, 2048, 2048)` | 256 KB | `True` | 4 | 673.41 | 596.23 | **1.129x** | Bit-exact (`torch.equal`) |
| `pto` | `(1024, 2048, 4096)` | 512 KB | `False` (fallback) | 6 | 362.66 | 361.72 | 1.003x | Bit-exact (`torch.equal`) |
