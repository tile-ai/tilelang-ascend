"""Chunk intra-subchunk token parallel for Ascend NPU (KDA chunk forward).

Migrated from FLA-KDA ``chunk_kda_fwd_intra_token_parallel`` (TileLang/CUDA,
see ``算子迁移/chunk_intra_token_parallel.py``). For every token ``s`` inside a
64-token chunk (4 sub-chunks of 16 tokens) and every head, this kernel
produces the intra-subchunk diagonal blocks of the gated KDA factors:

1. ``Aqk`` (B, S, H, 64): gated QK^T restricted to the same 16-token
   sub-chunk lower triangle INCLUDING the diagonal, written at column
   ``j % 64`` and scaled by ``scale``; zero elsewhere (explicitly written,
   so NaN-poisoned outputs are fully validated).
2. ``Akk`` (B, S, H, 16): beta-scaled gated KK^T restricted to the same
   sub-chunk STRICT lower triangle, gathered to the sub-chunk-relative
   column ``d = j - i_ts``; zero elsewhere (explicitly written).

Per-pair semantics (what the migration source computes literally):
    Aqk[b,s,h,j%64] = scale * sum_k Q[b,s,h,k]*K[b,j,h,k]*2^(GK[s,k]-GK[j,k])
                      for j in [i_ts, s] (diagonal included), else 0
    Akk[b,s,h,d]    = beta[b,s,h] * sum_k K[s,k]*K[j,k]*2^(GK[s,k]-GK[j,k])
                      for j = i_ts + d < s (strict lower), else 0

This kernel computes the same values through the chunk-level GEMM
factorization (equivalence proven in design.md 1.4; nog0 round: the g0
shift cancels exactly in the product, CPU-proven in
perf_tuning/nextgen/logs/nog0_break_log.md E0): per-channel gates factor
directly as ``2^G`` (A side) * ``2^-G`` (B side -- the two K variants
differ, mixing them yields ``2^(-G[c] - G[r])``), two gated GEMMs run over
the whole (64, DK) chunk, and host-precomputed VALUE masks select the
same-block lower triangles (``Mlo`` incl. diagonal for Aqk, ``Msmall``
after the Akk panel gather for the strict part). The (64,16) Akk panel is produced by four
(16,16) sub-region gather copies (probe-verified N12: sub-region copies
respect the parent buffer row stride) followed by the (64,16) strict mask
``Msmall[r, m] = [m < r % 16]`` -- Stage-3 iter1 replaced the original
collapse GEMM (``Akk_raw @ SelT^T``) with this path, eliminating the
Akk_raw V->C relay, the SelT GM->L1 hop, the Akk C->V relay and one GEMM
(values are fp32-exact: the gather selects one element per row and the
0/1 mask mul is exact; zero positions may differ from the old path only in
the sign of zero, inside tolerance). Domain narrowing vs the per-pair form: the
B-side factor ``2^-G`` overflows fp32 when a single channel accumulates
``|G| > 127``; the supported value-domain contract is ``max|G| <= 110.5``
per chunk (A side ``2^G <= 1`` always since G <= 0; with the natural g0
shift of ~4 the B side stays <= 2^114, fp32/bf16 exponent-safe; the
g0-era band ``max|g0 - GK| <= 110`` translates to this exactly, and
deep-decay inputs with g0 == 0 are bit-identical between both forms).

Developer mode: 4 pass_configs ON (AUTO_CV_COMBINE, AUTO_CV_SYNC,
AUTO_SYNC, MEMORY_PLANNING). No T.Scope / set_flag / wait_flag /
barrier_all. CV relay (wy_fast_bwd_split pattern): Vector computes gates in
UB -> T.copy(ub, l1) -> Cube gemm_v0 -> T.copy(frag, ub) -> Vector
masking/output. Phase 1 (gating chain + double GEMM) is line-aligned with
the sibling ``chunk_inter_solve_fused`` example whose UB liveness layout is
validated (~160KB peak); keep the instruction order stable when editing.

Ascend-specific patterns (inherited from the sibling, design.md 3.5):
- No 1D <- 2D[const_row, k] T.Parallel extraction (pass crashes); the
  chunk-first-token gate g0 is obtained by a 1-row GM load + tile broadcast.
- No runtime-column scalar gather (AICore exception); beta is instead staged
  host-side into a (B, H, S) transposed tensor (one torch NPU op per call,
  iter2) so each block reads a single contiguous 64-element row -- the
  pre-iter2 (64, H) compare/select/reduce extraction chain is gone.
- All arithmetic in fp32 (bf16 tile.mul unsupported); casts are per-operand
  right before each relay (early UB release).
- Relay discipline: every UB->L1 relay has a unique L1 dst; a relay
  destination buffer is never relayed again (route through a fresh buffer);
  every L0C->UB relay's first consumer is a tile op (anchors here:
  ``mul(scale)`` on Gqk, ``mul(beta_b2d)`` on Gkk, ``mul(1.0)`` on Akk).
- Block masks are host-precomputed VALUE matrices (elementwise mul), not
  compare bitmasks. Stage-3 iter1 removed the fp32 collapse GEMM and its
  SelT selector; the (16,16) sub-region gather copies that replaced them
  are probe-verified (N12, perf_tuning/probe_n.py).

deepopt (Stage-3 performance pass, 2026-11-23, perf_tuning/deepopt/):
- E8 quad grid + dual-frag-group rotation + gates-first chains (batch 3, the
  terminal form): each block now runs FOUR consecutive chunks as
  ``gate0 -> gate1 -> gate2 -> gate3 -> beta0/beta1 prep -> gemm0 -> gemm1 ->
  epi0 -> beta2 prep -> gemm2 -> epi1 -> beta3 prep -> gemm3 -> epi2 -> epi3``
  with two dependency chains (A: chunks 0/2 -> frag group a, B: chunks 1/3 ->
  frag group b). All 12 UB->L1 relay flags are set before the first GEMM, so
  the AIC fires gemm0/gemm1 back-to-back with no relay wait; the dual-group
  L0C rotation (4 x 16KB = 64KB) keeps the N17 in-flight limit at 2 per core.
  Measured effect (b3_e8_sess, back-to-back): AIC mid-stream flag waits
  (id4/id6) and the AIV fixpipe round-trip wait (id7) drop to ~0; the AIC
  startup wait (id0, a true dependency on gate0's first relay) amortizes over
  4 chunks. Kernel 2136.4 -> 1774.3us same-session (-16.9%).
- E9p4 mte2 preload: chunk i+1's four GM->UB loads issue right after gate_i's
  Ka relay (the MEMORY_PLANNING-proven insertion point), so the MTE2 DMA
  chains behind gate_i's remaining compute (PipeUtilization proved vec/mte2
  fully serial: overlap coefficient -1.0%).
- E6 consumer-side reorder: each epilogue's beta row load/cast/broadcast is
  hoisted into the preceding GEMM window (beta depends only on BetaT), and
  the Aqk mask/cast/store is interleaved BETWEEN the two L0C->UB relays
  (Gqk relay -> Aqk work -> Gkk relay), so Aqk work fills the fixpipe wait
  instead of idling at the second relay.
- E4 beta transpose: the host-side ``Beta.transpose(1,2).contiguous()`` torch
  op (169.6us on the representative shape) is replaced by an internal
  TileLang transpose kernel (~14us; bf16->fp32 -> T.tile.transpose -> bf16,
  bit-exact) writing the exact (B, H, S) layout the main kernel already
  consumes.
- Mechanism constraints honored (perf_tuning/deepopt/deepopt_log.md): N17
  (block L0C frag footprint caps per-core in-flight blocks: the E8 form keeps
  4 frag = 64KB -> 2 in-flight; 8 independent frag = 128KB drops to 1, which
  is why the E2 8-frag quad form stays dead), N16 (frag reuse across chains
  is precision-safe but costs conservative sync in the pre-E8 program
  orders), N18 (T.copy with an L0C fragment SUB-REGION as source corrupts --
  the epi keeps full (64,64) frag relays; both (16,16) and (32,64) probe
  forms broken).
  Net effect (msprof, n=20 medians): kernel 2813.6 -> 1774.3us (-36.9%),
  beta transpose 168.6 -> 14.0us; end-to-end total 2982.2 -> 1788us
  (-40.1%) on (1, 8192, 64, 128).

intra1000 (Stage-3 perf round 2, 2026-11-25/26, perf_tuning/nextgen/logs/
  intra1000_log.md + intra1000_r2_log.md): candidate s2_sched, msprof
  back-to-back 1789.6 -> 1695.3us (-5.3%, n>=21/22 two sessions consistent)
  vs the pre-round main. Value-exact scheduling changes (all threads=1, all
  passed the 4-shape bitexact gate):
  - S1 fine_sync: all 8 gemm_v0 calls use fine_sync=(None, None)
    (pass-owned sync edges; N2 id-space fix); removes 8 flag
    instructions/gemm, AIC scalar 6.53 -> 5.31us.
  - masks post-loading: the constant Mlo/Msmall UB staging moved AFTER
    gate3, off the AIC's id0 startup critical path (first consumed at
    epi0).
  - g0 staging: (block_DK,) 1D row load -> (1, block_DK) 2D slice load
    (s0 : s0 + 1 row window), removing the 1D<-2D extraction pattern.
  - Akk diagonal gather looped: the 4 explicit (16,16) sub-region copies
    per chunk become a T.serial(BS//BC) loop over a (4,16,16) staging
    buffer (2 copies/vid-iteration, region shapes preserved).
  threads=2 double-sub-core production was investigated and is NOT
  integrated: the 910B3 FFTS cross-core flag (dav_c220 GetffstMsg packs
  only (mode&0x3, flagId&0xf)) exposes no per-sub-core latch addressing,
  so a threads=2 V2C relay's second Set is unobservable to the AIC and
  the read races on the in-flight half (I1000R2: 2 hang + 1 ineffective
  protocol variants; archived as env-gated dead code, see the R2 log).

intra_final (Stage-3 perf round 3, 2026-11-26/27, perf_tuning/nextgen/logs/
  intra_final_log.md): candidate lcD, final integration pair old-main
  1705.5 (n=21) vs integrated 1612.5 (n=23) = -5.45% same-session
  (bracketed evening sessions: main 1690.3/1655.4 vs lcD 1567.3,
  n=25/23/25, -5.3%..-7.3% across the drift band).
  Value-exact scheduling change (threads=1, 4-shape bitwise gate PASS):
  - L-C "issue-at-death" successor preloads: the E9p4 block (chunk c+1's
    four loads issued together after gate_c's Ka relay) is split per load
    -- Q[c+1] issues right after cast(Qf_c) (the raw Q_ub_c's death read),
    K[c+1] right after cast(Kf_c), and GK[c+1]+g0[c+1] stay at the Ka-relay
    point. The successor Q/K transfers then run behind the remainder of
    gate_c's vector chain and land with a full gate of slack, and the GK
    descriptor rides alone in the MTE2 queue (no longer serialized behind
    the two 16KB Q/K transfers), arriving earlier at gate_{c+1}'s sub.
    Mechanism: the AIV vec/mte2 pipes were measured fully serial
    (overlap -1.0%); issue-at-depth lets mte2 shadow vec.
  - Rejected same-round (see the log): 1-chunk 4-in-flight blocks (L-B,
    +80% -- per-task mask/beta/startup amortization loss, AIC consumption
    is program-ordered), gate-head GK preload (MEMORY_PLANNING rejects at
    -1.5KB headroom; Qg_ub/Qg_ub_c1 allocation failures recorded), Qf/Kf
    head-cast reorder (planner reject / runtime regression +7%), beta-prep
    batching (neutral -0.33%, below the 3% bar). quad->oct is out of
    reach: 40 CrossCore relays exceed the 20-id proven FFTS budget.
n21_break (Stage-3 perf round 4, 2026-11-27, perf_tuning/nextgen/logs/
  n21_break_log.md): candidate intra_n21_e5 (E5 2-head merged tasks),
  msprof 3-pair interleaved vs the pre-round main: main medians in the
  1551-1607 band vs E5 1410.5 (kernel, steady-state p25-p75 within 3us
  per session) = -12.1%; with the E4 beta transpose (+14.0us) the
  end-to-end total is ~1424.5 vs 1626.5 (-12.4%).
  Value-exact scheduling change only (threads=1, 4-shape bitwise gate
  PASS 8/8, --level all Test Passed, 500x stability zero hangs / zero
  NaN with bitwise checkpoints every 100):
  - E5 task merge: each block now processes a (chunk quad, batch, head
    PAIR) = 8 chunk units (head bh units 0-3, head bh1 units 4-7) in one
    straight-line task. total_blocks = num_quads * B * (H // 2) -- the
    task count halves, so the per-task boundary costs (the AIC id0
    startup wait + the FFTS dispatch point) amortize over two heads. The
    relay count per task grows to 40 (24 V2C + 16 C2V); the V2C side
    exceeds the 16-latch Set-side bank and relies on sequential latch
    reuse -- the wrap-safety derivation (chunk-increasing latch user
    sequences, margins >= 2 chunk intervals, cross-task in-flight
    margins >= 11us) is in the n21_break log; the 40-id same-order
    precedent is intra_pipe P-1b0. L1 relay staging 24 x 16KB = 384KB;
    L0C keeps the a/b frag rotation at 4 x 16KB = 64KB (N17 2-in-flight
    preserved; even units chain A, odd units chain B).
  - X2 gk-first load split on unit0: GK (32KB burst) + g0 lead the MTE2
    queue so the t-chain starts at the burst landing; Q/K issue behind
    the exp and shadow the t-chain vector work (the lcD issue-at-death
    pattern applied to the task head). Measured id0 5.32 -> 4.74.
  - Rejected the same round (see the log): the N21 merged-workspace-WAW
    hypothesis (REFUTED by codegen: relay flags are per-site, workspace
    is per-block-slot, no cross-core Wait before V2C writes); F-2
    same-pipe barrier removal (no reproducible wall effect once the
    +/-5% session-level bimodal noise was controlled with 3-pair
    interleaved measurement); 4-head merge (MEMORY_PLANNING rejects the
    16-unit epi staging).


nog0 (Stage-3 perf round 5, 2026-11-30, perf_tuning/nextgen/logs/
  nog0_break_log.md): the g0 factorization is mathematically redundant --
  2^(G_r-G_c) = 2^G_r * 2^-G_c, the g0 shift cancels exactly in the product
  (CPU equivalence proof + bf16-emulation in the log's E0). The gating chain
  drops the per-unit g0 row load (512B DMA), the (64,DK) fp32 broadcast and
  the sub; t_a = exp(G*ln2) / t_b = exp(-G*ln2) come straight from G. Value
  domain: the safety band translates from max|g0-GK| <= 110 to |G| <= 110.5
  (A-side 2^G <= 1 always; B-side 2^-G <= 2^114 with the natural g0 shift,
  fp32/bf16 exponent-safe; deep-decay inputs have g0 == 0 so their path is
  bit-identical). Numerics: two bf16 factors per side in both forms -- the
  kernel-vs-golden error keeps the same distribution (E0 emul max_abs
  8.3e-04..1.18e-03 vs the g0 form's 7.4e-04..1.13e-03); cross-form
  kernel-vs-old-main difference is predicted at bf16-rounding level
  (max ~1.8e-03, reported separately at the precision gate).


bf16-C2V (Stage-3 perf round 6 e2, 2026-11-30, perf_tuning/nextgen/logs/
  panel_break_log.md): the e1 panel-read form regressed (+56us) -- its 64
  512-byte panel DMAs each pay a per-iteration V<->MTE2 flag-handshake fixed
  cost (aiv mte2 23.3 -> 31.0us despite 8x fewer bytes), while its AIC side
  DELIVERED (fixpipe 4.69 -> 3.33us for the halved bf16 writes). e2 keeps the
  winning half: every (64,64) C2V relay goes through a per-site user-level
  bf16 Scratch tensor -- the AIC fixpipe writes fp32 L0C -> bf16 GM directly
  (probe probe_l0c_gm_bf16), halving the FIX write and the V read-back
  (16KB -> 8KB per matrix) -- but the V side reads each matrix back in ONE
  full 8KB DMA (16 handshakes per task, same as the pass-relay form) and
  keeps the full-matrix epilogue shapes:
  - Aqk epi: bf16 read-back -> cast fp32 -> mul Mlo (64,64) -> cast -> store.
    Values are value-bit-identical to the old form on all gates
    (bf16(bf16(G)*1.0) == bf16(G) at scale=1; the NaN/Inf propagation
    through the masked zero regions (NaN*0 == NaN) is PRESERVED -- all
    boundary cases keep their PASS status).
  - Akk epi: bf16 read-back -> UB-side (16,16) panel gather into the stacked
    (64,16) bf16 layout (the N12 sub-region form) -> cast fp32 -> msmall ->
    beta value-matrix (the (64,64) beta broadcast and the fp32 gather
    staging are gone). One extra bf16 pre-rounding on Gkk (fixpipe
    CAST_RINT): Akk-vs-old-main max_abs 9.766e-04 (1 bf16 ulp class, the
    e1-measured profile), deep-decay p50 4.77e-07.
  Wall model (measured, s1): task = max(aic_time, aiv_time/2) + boundary;
  e2 targets aic 25.3 -> ~22.2 (fixpipe/mte2/scalar relief) with aiv back
  under 2*22.2.



relay_merge (Stage-3 perf round 7, 2026-11-30/12-01, perf_tuning/nextgen/
  logs/relay_merge_log.md): the 24 per-site V2C workspace relays (3 x
  Qg/Ka/Kb x 8 units) are routed through 8 per-unit USER Scratch tensors
  (total_blocks, 192, DK) bf16 -- one tensor NAME per unit, so the combinecv
  user-tensor pairing (per (name, direction): last V write -> first AIC
  read) merges the unit's 3 relay legs into ONE flag pair: 24 -> 8 V2C
  pairs, 16 fewer CrossCoreWaitFlag issues on the AIC and 16 fewer Set
  issues on the AIV (probe_relay_p1: bitexact vs the 3-independent-tensor
  control, 100x stable). The AIC reads are explicit T.copy page reads
  placed consumer-side exactly where the pass scheduled the workspace reads
  (Qg+Kb -> gemm0 -> Ka -> gemm1), into the SAME 24 independent L1 dsts
  (N3 discipline preserved); the L1 dsts are written by GM->L1 copies of
  user tensors -- the SelT single-hop GM->L1 precedent class. d2 stacks the
  cat3d form: the 3 b16 temps per unit collapse into ONE (3,64,DK) bf16
  buffer, the 3 casts retarget its 3D pages (PROBE_L-green page-cast form)
  and ONE 48KB UB->GM write ships the unit (mte3 24 -> 8;
  probe_relay_p2 cat3d GREEN on the real [cid]-pinned slot geometry --
  (total_blocks,192,DK) row-window, NOT a 4D slot whose pinned leading dim
  breaks the fold and ships only page 0). D3 (column-concat single-read +
  gemm column slices) is CLOSED by probe_relay_p4 RED: gm_to_l1 lowers via
  Nd2Nz to a zN FRACTAL L1 layout, but the gemm operand lowering computes
  flat row-major element offsets (l1_wide[256] vs the true band offset
  8192) -- the C4 design-gap signature; P3 (GM column-band writes) itself
  is GREEN (realdstN=384 byte-granular dst stride). Value-exact scheduling
  change only: identical operand bytes, identical gemm inputs -- the 4-shape
  gate is value-bitexact vs the pre-round main.


micro_bundle (Stage-3 perf round 8, 2026-12-01, perf_tuning/nextgen/
  logs/micro_bundle_log.md): bundles every verified bitwise-equal
  sub-threshold building block (user-authorized exception: the 3% adoption
  line's anti-noise rationale does not apply to items whose bitwise gate
  removes correctness risk; direction confirmed by per-item quick sessions
  and the terminal >=3-interleaved-session median). Terminal kernel 1258.5
  -> 1234.0us (-1.65% same-session median pair; 3/3 sessions won with
  fully disjoint bands; combined 1272.7 -> 1248.2 incl. the 14.2us beta
  transpose). Items:
  - D1 INTEGRATED: the round-7 candidate intra_merge_d1.py merged verbatim
    (24 V2C workspace relays -> 8 per-unit user Scratch tensors, V2C flag
    pairs 24 -> 8; AIC-side explicit page reads keep the 24 independent L1
    dsts). Re-verified: 4-shape bitexact vs the pre-round main, --level all
    26/0 + boundary 27/0, 500x/200x/200x bitwise-stable, quick-session
    pair -7.7us (history: -12.8us 3-session median).
  - N5 opt-in enabled (TL_ASCEND_GEMM_FINE_NO_MBAR=1, scoped to THIS
    kernel's compilation by _fetch_main_kernel): gemm_v0_fine's internal
    per-mma PipeBarrier<PIPE_M> compiled out (16 gemm_v0_fine call sites);
    the -D flag lands in the bisheng command AND the kernel cache key, so
    the two builds never alias; default global path stays byte-identical
    (verified: flags ['-O2'] unchanged with the env unset). Bitexact 4/4;
    quick-session pair +0.3us (noise-flat -- kept: bitwise-safe,
    mechanism-validated class).
  - N4 F-2 opt-in enabled (TL_ASCEND_SYNC_NO_SAMEPIPE_BARRIER=1, same
    scoping): the sync-insert pass drops every same-pipe PipeBarrier
    (codegen forensics: 187 -> 0), relying on the pipes' architectural FIFO
    (M/FIX/MTE2/V). The env is read per pass invocation and does NOT enter
    the cache key -- same-source default/opt-in builds differ only through
    a fresh compile, which the test/bench SOP guarantees
    (tilelang.disable_cache / TILELANG_CLEAR_CACHE=1). Bitexact 4/4;
    quick-session pair -12.3us (the largest single item in this bundle).
  - BetaT row-load hoist (intra_final_ld class) RETESTED AND DROPPED: the
    8-unit-form variant (all eight beta preps batched in the post-gates
    window, candidates/intra_mb_ld8.py) is bitexact and planner-accepted,
    but 2/3 quick sessions won with a -2.5us median inside session noise
    (vs the -0.33% quad-form history) -- fails the bitwise + 3/3-session
    standard; absorbed by the 8-unit structure, not integrated.
  Terminal regression: --level all 26 PASS / 0 FAIL, boundary 27 PASS /
  0 WARN, 4-shape bitexact vs the pre-round main, 500x sentinel + 200x
  rep512 + 200x decay105 bitwise-stable zero-NaN zero-hang, outputs
  NaN-poisoned per call as always.


c2v_merge (Stage-3 perf round 9, 2026-12-01, perf_tuning/nextgen/
  logs/c2v_merge_log.md): final in-mechanism micro-sweep. Kernel 1234.0
  -> 1223.3us (median pair of 3 interleaved sessions, 3/3 won, bands
  disjoint in s1/s3; cand p50 band 1221.7-1229.8 vs ctrl 1237.8-1251.1);
  combined 1248.2 -> 1237.5us incl. the 14.2us beta transpose. Items:
  - C2V READ-BACK MERGE (bitexact scheduling change, the item-1 hard gate):
    each unit's two per-site e2 Scratch tensors collapse into ONE
    (total_blocks, 128, 64) bf16 row-window tensor -- the AIC fixpipe
    writes the Gqk/Gkk pages into [cid, 0:64, :] / [cid, 64:128, :] of the
    SAME name (combinecv user-tensor pairing merges the unit's two C2V
    pairs into one: 16 -> 8 pairs, 24 -> 16 total CrossCore pairs), and
    the V side reads the whole 16KB slab back in ONE contiguous DMA then
    N12 row-splits it into the unchanged downstream buffers (V-side C2V
    mte2 transactions 16 -> 8). Values are value-bit-identical: same
    fixpipe CAST_RINT bytes, only the transport changed -- 4-shape gate
    BITEXACT vs the pre-round main, boundary 27/0 kept. Probe discipline
    (probe_c2vm_p1/p1b): the briefing's 4D (total_blocks, 2, 64, 64)
    slot form is RED -- the [cid, :, :, :] 3-free-dim read breaks the
    fold to maskShapeM=64 = page 0 only (the relay-round P2-RED
    signature); the row-window form lowers to the full maskShapeM=128
    region and is 100x + 500x stable. Measured pipe deltas/block:
    aiv_mte2 21.9 -> 20.5, aic_scalar 12.6 -> 12.2, aiv_vec +0.4 (the
    16 added N12 row-split copies); the wall is AIC-bound so the
    AIV-side savings are partly absorbed -- realized -14.8us median pair
    (briefing estimate -50..75 assumed the wall followed the read side).
  - HOST ORCHESTRATION (poison_outputs option): run_* gains
    ``poison_outputs=True`` (default; the NaN-poison test contract is
    unchanged, fills stay on the launch stream in program order).
    ``poison_outputs=False`` allocates via torch.empty and skips the two
    ~80MiB NaN fills entirely -- the real-pipeline
    preallocated/reused-output scenario, -91..-104us E2E wall
    (interleaved p50; the fills cost ~104us of device+submit time, not
    the 44us briefed); the kernel's write-every-element contract makes
    the outputs bitwise-identical to the poisoned path (probe_c2vm_p2).
    The briefed parallel-stream fill overlap was probed and DROPPED as a
    net loss: the torch.npu.stream() context switch alone costs ~68.5us
    host vs the 14.2us transpose it could overlap; a dual-event sync adds
    +34us (bisect_c2vm_e2*.py).
  Terminal gates: --level all 26 PASS / 0 FAIL + boundary 27 PASS /
  0 WARN; 4-shape bitexact vs the pre-round main; 500x x 3 shapes
  bitwise-stable zero-NaN zero-hang; outputs NaN-poisoned per call in
  the default mode.
  """


import os

import tilelang
import torch
import torch.nn.functional as F
from tilelang import language as T

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}

CAST_LOW2HIGH = "CAST_NONE"
CAST_HIGH2LOW = "CAST_RINT"
LN2 = 0.6931471805599453  # 2^x == exp(x * ln2)

# H domain freeze (Stage-2 probe conclusion, kept as the supported-domain
# contract): the pre-iter2 beta-extraction chain ((64,H) fp32 staging) was
# probe-bounded on 910B3 at H=176 worst-case DK=128 (H=192 failed
# AscendMemoryPlanning with bmask 49152B vs 0 available). Stage-3 iter2
# removed that chain (Beta now arrives as a (B,H,S) transposed staging and
# the kernel reads a contiguous (64,) row), so the original UB-exhaustion
# mechanism no longer applies -- but MAX_H stays frozen at the probe-proven
# boundary: widening the supported domain is a Stage-2/design decision
# (L2 domain-rejection tests pin this bound), not a Stage-3 tuning move.
MAX_H = 176


@tilelang.jit(pass_configs=pass_configs)
def chunk_intra_token_parallel_fwd(
    B,
    S,
    H,
    DK,
    scale,
    chunk_size=64,
    sub_chunk_size=16,
    input_dtype="bfloat16",
    output_dtype="bfloat16",
    gate_dtype="float32",
    accum_dtype="float32",
):
    BS = chunk_size
    BC = sub_chunk_size
    assert BS == 64 and BC == 16, "static structure handles chunk_size=64 / sub_chunk_size=16"
    assert input_dtype == "bfloat16" and output_dtype == "bfloat16", "bf16 I/O contract"
    assert gate_dtype == "float32" and accum_dtype == "float32", "fp32 gate/accum contract"
    assert DK % 16 == 0, "fractal 16 alignment required (DK % 16 == 0)"
    assert DK <= 128, "DK <= 128 (single-tile GEMM)"
    assert S % BS == 0, "only full chunks supported (S must be a multiple of chunk_size)"
    assert H % 16 == 0, "H must be a multiple of 16"
    assert H <= MAX_H, f"H={H} exceeds the Beta staging bound (H <= {MAX_H})"

    block_DK = DK
    num_chunks = S // BS
    # E5: one block per (chunk QUAD, batch, head PAIR) -- 2 heads x 4 chunks
    # = 8 units per task; task count halves, per-task boundary costs
    # (id0 startup wait + FFTS dispatch) amortize over 2 heads.
    num_quads = (num_chunks + 3) // 4
    HP = H // 2
    total_blocks = num_quads * B * HP

    Q_shape = (B, S, H, DK)
    BetaT_shape = (B, H, S)
    Aqk_shape = (B, S, H, BS)
    Akk_shape = (B, S, H, BC)

    @T.prim_func
    def kernel(
        Q: T.Tensor(Q_shape, dtype=input_dtype),  # type: ignore
        K: T.Tensor(Q_shape, dtype=input_dtype),  # type: ignore
        GK: T.Tensor(Q_shape, dtype=gate_dtype),  # type: ignore
        BetaT: T.Tensor(BetaT_shape, dtype=input_dtype),  # type: ignore
        Aqk: T.Tensor(Aqk_shape, dtype=output_dtype),  # type: ignore
        Akk: T.Tensor(Akk_shape, dtype=output_dtype),  # type: ignore
        Mlo_c: T.Tensor((1, BS, BS), dtype=gate_dtype),  # type: ignore
        Msmall_c: T.Tensor((1, BS, BC), dtype=gate_dtype),  # type: ignore
        Scratch_c2v_e0: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e1: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e2: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e3: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e4: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e5: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e6: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_c2v_e7: T.Tensor((total_blocks, 2 * BS, BS), dtype=output_dtype),  # type: ignore
        Scratch_v2c_e0: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e1: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e2: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e3: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e4: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e5: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e6: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
        Scratch_v2c_e7: T.Tensor((total_blocks, 3 * BS, block_DK), dtype=input_dtype),  # type: ignore
    ):
        with T.Kernel(total_blocks, threads=1, is_npu=True) as (cid):
            bp = cid // (B * HP)
            rest = cid % (B * HP)
            bb = rest // HP
            hp = rest % HP
            bh = hp * 2
            bh1 = hp * 2 + 1
            bc0 = bp * 4
            s0 = bc0 * BS
            bc1 = T.min(bp * 4 + 1, num_chunks - 1)
            s1 = bc1 * BS
            bc2 = T.min(bp * 4 + 2, num_chunks - 1)
            s2 = bc2 * BS
            bc3 = T.min(bp * 4 + 3, num_chunks - 1)
            s3 = bc3 * BS


            # ------------------------------------------------------------------
            # unit0 gating buffer set (head bh, chunk bc0).
            # ------------------------------------------------------------------
            Qg_l1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit1 gating set (head bh, chunk bc1) --
            Qg_l1_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c1 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c1 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit2 gating set (head bh, chunk bc2) --
            Qg_l1_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c2 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c2 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit3 gating set (head bh, chunk bc3) --
            Qg_l1_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c3 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c3 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit4 gating set (head bh1, chunk bc0) --
            Qg_l1_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c4 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c4 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit5 gating set (head bh1, chunk bc1) --
            Qg_l1_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c5 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c5 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit6 gating set (head bh1, chunk bc2) --
            Qg_l1_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c6 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c6 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            # ---- unit7 gating set (head bh1, chunk bc3) --
            Qg_l1_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_l1_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_l1_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Q_ub_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            K_ub_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            G_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            t_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qf_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kf_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Ka_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Kb_ub_c7 = T.alloc_shared((BS, block_DK), dtype=gate_dtype)
            Qg_b16_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Ka_b16_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)
            Kb_b16_c7 = T.alloc_shared((BS, block_DK), dtype=input_dtype)

            # ---- chain frags: A serves even units (0/2/4/6), B odd (1/3/5/7).
            # 4 x 16KB = 64KB keeps N17 at 2 in-flight blocks per core.
            Gqk_frag_a = T.alloc_fragment((BS, BS), dtype=accum_dtype)
            Gkk_frag_a = T.alloc_fragment((BS, BS), dtype=accum_dtype)
            Gqk_frag_b = T.alloc_fragment((BS, BS), dtype=accum_dtype)
            Gkk_frag_b = T.alloc_fragment((BS, BS), dtype=accum_dtype)

            # ---- gate u0 (unit0 Phase 1): x2 variant (gk-first split: GK+g0
            # loads lead so the t-chain starts at the 32KB burst's landing
            # instead of waiting for the full 4-load queue drain; Q/K issue
            # behind the exp and shadow the t-chain's vector work).
            T.copy(GK[bb, s0 : s0 + BS, bh, :], G_ub)
            T.tile.mul(t_ub, G_ub, LN2)
            T.tile.exp(t_ub, t_ub)
            T.copy(Q[bb, s0 : s0 + BS, bh, :], Q_ub)
            T.copy(K[bb, s0 : s0 + BS, bh, :], K_ub)
            T.tile.cast(Qf_ub, Q_ub, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s1 : s1 + BS, bh, :], Q_ub_c1)
            T.tile.mul(Qg_ub, Qf_ub, t_ub)
            T.tile.cast(Qg_b16, Qg_ub, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16, Scratch_v2c_e0[cid, 0 : BS, :])
            T.tile.cast(Kf_ub, K_ub, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s1 : s1 + BS, bh, :], K_ub_c1)
            T.tile.mul(Ka_ub, Kf_ub, t_ub)
            T.tile.cast(Ka_b16, Ka_ub, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16, Scratch_v2c_e0[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s1 : s1 + BS, bh, :], G_ub_c1)
            T.tile.mul(t_ub, G_ub, -LN2)
            T.tile.exp(t_ub, t_ub)
            T.tile.mul(Kb_ub, Kf_ub, t_ub)
            T.tile.cast(Kb_b16, Kb_ub, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16, Scratch_v2c_e0[cid, 2 * BS : 3 * BS, :])
            # ---- gate u1 (unit1 Phase 1): lc variant (qk=cast, gk=e9p4).
            T.tile.mul(t_ub_c1, G_ub_c1, LN2)
            T.tile.exp(t_ub_c1, t_ub_c1)
            T.tile.cast(Qf_ub_c1, Q_ub_c1, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s2 : s2 + BS, bh, :], Q_ub_c2)
            T.tile.mul(Qg_ub_c1, Qf_ub_c1, t_ub_c1)
            T.tile.cast(Qg_b16_c1, Qg_ub_c1, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c1, Scratch_v2c_e1[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c1, K_ub_c1, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s2 : s2 + BS, bh, :], K_ub_c2)
            T.tile.mul(Ka_ub_c1, Kf_ub_c1, t_ub_c1)
            T.tile.cast(Ka_b16_c1, Ka_ub_c1, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c1, Scratch_v2c_e1[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s2 : s2 + BS, bh, :], G_ub_c2)
            T.tile.mul(t_ub_c1, G_ub_c1, -LN2)
            T.tile.exp(t_ub_c1, t_ub_c1)
            T.tile.mul(Kb_ub_c1, Kf_ub_c1, t_ub_c1)
            T.tile.cast(Kb_b16_c1, Kb_ub_c1, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c1, Scratch_v2c_e1[cid, 2 * BS : 3 * BS, :])
            # ---- gate u2 (unit2 Phase 1): lc variant (qk=cast, gk=e9p4).
            T.tile.mul(t_ub_c2, G_ub_c2, LN2)
            T.tile.exp(t_ub_c2, t_ub_c2)
            T.tile.cast(Qf_ub_c2, Q_ub_c2, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s3 : s3 + BS, bh, :], Q_ub_c3)
            T.tile.mul(Qg_ub_c2, Qf_ub_c2, t_ub_c2)
            T.tile.cast(Qg_b16_c2, Qg_ub_c2, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c2, Scratch_v2c_e2[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c2, K_ub_c2, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s3 : s3 + BS, bh, :], K_ub_c3)
            T.tile.mul(Ka_ub_c2, Kf_ub_c2, t_ub_c2)
            T.tile.cast(Ka_b16_c2, Ka_ub_c2, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c2, Scratch_v2c_e2[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s3 : s3 + BS, bh, :], G_ub_c3)
            T.tile.mul(t_ub_c2, G_ub_c2, -LN2)
            T.tile.exp(t_ub_c2, t_ub_c2)
            T.tile.mul(Kb_ub_c2, Kf_ub_c2, t_ub_c2)
            T.tile.cast(Kb_b16_c2, Kb_ub_c2, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c2, Scratch_v2c_e2[cid, 2 * BS : 3 * BS, :])
            # ---- gate u3 (unit3 Phase 1): lc variant (qk=cast, gk=e9p4).
            T.tile.mul(t_ub_c3, G_ub_c3, LN2)
            T.tile.exp(t_ub_c3, t_ub_c3)
            T.tile.cast(Qf_ub_c3, Q_ub_c3, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s0 : s0 + BS, bh1, :], Q_ub_c4)
            T.tile.mul(Qg_ub_c3, Qf_ub_c3, t_ub_c3)
            T.tile.cast(Qg_b16_c3, Qg_ub_c3, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c3, Scratch_v2c_e3[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c3, K_ub_c3, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s0 : s0 + BS, bh1, :], K_ub_c4)
            T.tile.mul(Ka_ub_c3, Kf_ub_c3, t_ub_c3)
            T.tile.cast(Ka_b16_c3, Ka_ub_c3, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c3, Scratch_v2c_e3[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s0 : s0 + BS, bh1, :], G_ub_c4)
            T.tile.mul(t_ub_c3, G_ub_c3, -LN2)
            T.tile.exp(t_ub_c3, t_ub_c3)
            T.tile.mul(Kb_ub_c3, Kf_ub_c3, t_ub_c3)
            T.tile.cast(Kb_b16_c3, Kb_ub_c3, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c3, Scratch_v2c_e3[cid, 2 * BS : 3 * BS, :])
            # ---- gate u4 (unit4 Phase 1): lc variant (qk=cast, gk=e9p4).
            T.tile.mul(t_ub_c4, G_ub_c4, LN2)
            T.tile.exp(t_ub_c4, t_ub_c4)
            T.tile.cast(Qf_ub_c4, Q_ub_c4, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s1 : s1 + BS, bh1, :], Q_ub_c5)
            T.tile.mul(Qg_ub_c4, Qf_ub_c4, t_ub_c4)
            T.tile.cast(Qg_b16_c4, Qg_ub_c4, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c4, Scratch_v2c_e4[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c4, K_ub_c4, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s1 : s1 + BS, bh1, :], K_ub_c5)
            T.tile.mul(Ka_ub_c4, Kf_ub_c4, t_ub_c4)
            T.tile.cast(Ka_b16_c4, Ka_ub_c4, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c4, Scratch_v2c_e4[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s1 : s1 + BS, bh1, :], G_ub_c5)
            T.tile.mul(t_ub_c4, G_ub_c4, -LN2)
            T.tile.exp(t_ub_c4, t_ub_c4)
            T.tile.mul(Kb_ub_c4, Kf_ub_c4, t_ub_c4)
            T.tile.cast(Kb_b16_c4, Kb_ub_c4, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c4, Scratch_v2c_e4[cid, 2 * BS : 3 * BS, :])
            # ---- gate u5 (unit5 Phase 1): lc variant (qk=cast, gk=e9p4).
            T.tile.mul(t_ub_c5, G_ub_c5, LN2)
            T.tile.exp(t_ub_c5, t_ub_c5)
            T.tile.cast(Qf_ub_c5, Q_ub_c5, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s2 : s2 + BS, bh1, :], Q_ub_c6)
            T.tile.mul(Qg_ub_c5, Qf_ub_c5, t_ub_c5)
            T.tile.cast(Qg_b16_c5, Qg_ub_c5, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c5, Scratch_v2c_e5[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c5, K_ub_c5, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s2 : s2 + BS, bh1, :], K_ub_c6)
            T.tile.mul(Ka_ub_c5, Kf_ub_c5, t_ub_c5)
            T.tile.cast(Ka_b16_c5, Ka_ub_c5, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c5, Scratch_v2c_e5[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s2 : s2 + BS, bh1, :], G_ub_c6)
            T.tile.mul(t_ub_c5, G_ub_c5, -LN2)
            T.tile.exp(t_ub_c5, t_ub_c5)
            T.tile.mul(Kb_ub_c5, Kf_ub_c5, t_ub_c5)
            T.tile.cast(Kb_b16_c5, Kb_ub_c5, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c5, Scratch_v2c_e5[cid, 2 * BS : 3 * BS, :])
            # ---- gate u6 (unit6 Phase 1): lc variant (qk=cast, gk=e9p4).
            T.tile.mul(t_ub_c6, G_ub_c6, LN2)
            T.tile.exp(t_ub_c6, t_ub_c6)
            T.tile.cast(Qf_ub_c6, Q_ub_c6, CAST_LOW2HIGH, BS * block_DK)
            T.copy(Q[bb, s3 : s3 + BS, bh1, :], Q_ub_c7)
            T.tile.mul(Qg_ub_c6, Qf_ub_c6, t_ub_c6)
            T.tile.cast(Qg_b16_c6, Qg_ub_c6, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c6, Scratch_v2c_e6[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c6, K_ub_c6, CAST_LOW2HIGH, BS * block_DK)
            T.copy(K[bb, s3 : s3 + BS, bh1, :], K_ub_c7)
            T.tile.mul(Ka_ub_c6, Kf_ub_c6, t_ub_c6)
            T.tile.cast(Ka_b16_c6, Ka_ub_c6, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c6, Scratch_v2c_e6[cid, BS : 2 * BS, :])
            T.copy(GK[bb, s3 : s3 + BS, bh1, :], G_ub_c7)
            T.tile.mul(t_ub_c6, G_ub_c6, -LN2)
            T.tile.exp(t_ub_c6, t_ub_c6)
            T.tile.mul(Kb_ub_c6, Kf_ub_c6, t_ub_c6)
            T.tile.cast(Kb_b16_c6, Kb_ub_c6, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c6, Scratch_v2c_e6[cid, 2 * BS : 3 * BS, :])
            # ---- gate u7 (unit7 Phase 1): lc variant -- last unit,
            # no successor preload.
            T.tile.mul(t_ub_c7, G_ub_c7, LN2)
            T.tile.exp(t_ub_c7, t_ub_c7)
            T.tile.cast(Qf_ub_c7, Q_ub_c7, CAST_LOW2HIGH, BS * block_DK)
            T.tile.mul(Qg_ub_c7, Qf_ub_c7, t_ub_c7)
            T.tile.cast(Qg_b16_c7, Qg_ub_c7, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Qg_b16_c7, Scratch_v2c_e7[cid, 0 : BS, :])
            T.tile.cast(Kf_ub_c7, K_ub_c7, CAST_LOW2HIGH, BS * block_DK)
            T.tile.mul(Ka_ub_c7, Kf_ub_c7, t_ub_c7)
            T.tile.cast(Ka_b16_c7, Ka_ub_c7, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Ka_b16_c7, Scratch_v2c_e7[cid, BS : 2 * BS, :])
            T.tile.mul(t_ub_c7, G_ub_c7, -LN2)
            T.tile.exp(t_ub_c7, t_ub_c7)
            T.tile.mul(Kb_ub_c7, Kf_ub_c7, t_ub_c7)
            T.tile.cast(Kb_b16_c7, Kb_ub_c7, CAST_HIGH2LOW, BS * block_DK)
            T.copy(Kb_b16_c7, Scratch_v2c_e7[cid, 2 * BS : 3 * BS, :])

            # Shared host-constant masks, loaded AFTER the last gate (off the
            # AIC's id0 startup path; first consumed at epi0).
            mlo_ub = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.copy(Mlo_c[0, :, :], mlo_ub)
            msmall_ub = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.copy(Msmall_c[0, :, :], msmall_ub)

            # ---- epi0 beta prep (E6: fills the gemm window).
            beta_1d_p0 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh, s0 : s0 + BS], beta_1d_p0)
            beta_ub_p0 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p0, beta_1d_p0, CAST_LOW2HIGH, BS)
            beta_b2d16_p0 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p0, beta_ub_p0, axis=1)
            # ---- epi1 beta prep (E6: fills the gemm window).
            beta_1d_p1 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh, s1 : s1 + BS], beta_1d_p1)
            beta_ub_p1 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p1, beta_1d_p1, CAST_LOW2HIGH, BS)
            beta_b2d16_p1 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p1, beta_ub_p1, axis=1)
            # ---- gemm pair u0 (unit0 Phase 2, chain A).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e0[cid, 0 : BS, :], Qg_l1)
            T.copy(Scratch_v2c_e0[cid, 2 * BS : 3 * BS, :], Kb_l1)
            T.gemm_v0(
                Qg_l1,
                Kb_l1,
                Gqk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e0[cid, BS : 2 * BS, :], Ka_l1)
            T.gemm_v0(
                Ka_l1,
                Kb_l1,
                Gkk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- gemm pair u1 (unit1 Phase 2, chain B).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e1[cid, 0 : BS, :], Qg_l1_c1)
            T.copy(Scratch_v2c_e1[cid, 2 * BS : 3 * BS, :], Kb_l1_c1)
            T.gemm_v0(
                Qg_l1_c1,
                Kb_l1_c1,
                Gqk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e1[cid, BS : 2 * BS, :], Ka_l1_c1)
            T.gemm_v0(
                Ka_l1_c1,
                Kb_l1_c1,
                Gkk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi0 (unit0 Phase 2/3, chain A). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_a, Scratch_c2v_e0[cid, 0 : BS, :])
            T.copy(Gkk_frag_a, Scratch_c2v_e0[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e0 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e0[cid, 0 : 2 * BS, :], C2V_b16_e0)
            Gqk_b16_e0 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e0[0 : BS, :], Gqk_b16_e0)
            Gqk_ub_e0 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e0, Gqk_b16_e0, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e0, Gqk_ub_e0, mlo_ub)
            Aqk_b16_e0 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e0, Gqk_ub_e0, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e0, Aqk[bb, s0 : s0 + BS, bh, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e0 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e0[BS : 2 * BS, :], Gkk_b16_e0)
            Akk_stk_b_e0 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e0 in T.serial(BS // BC):
                T.copy(Gkk_b16_e0[t_gather_e0 * BC : (t_gather_e0 + 1) * BC, t_gather_e0 * BC : (t_gather_e0 + 1) * BC], Akk_stk_b_e0[t_gather_e0 * BC : (t_gather_e0 + 1) * BC, :])
            Akk_ub_e0 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e0, Akk_stk_b_e0, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e0, Akk_ub_e0, msmall_ub)
            T.tile.mul(Akk_ub_e0, Akk_ub_e0, beta_b2d16_p0)
            Akk_b16_e0 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e0, Akk_ub_e0, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e0, Akk[bb, s0 : s0 + BS, bh, :])
            # ---- epi1 (unit1 Phase 2/3, chain B). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_b, Scratch_c2v_e1[cid, 0 : BS, :])
            T.copy(Gkk_frag_b, Scratch_c2v_e1[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e1 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e1[cid, 0 : 2 * BS, :], C2V_b16_e1)
            Gqk_b16_e1 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e1[0 : BS, :], Gqk_b16_e1)
            Gqk_ub_e1 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e1, Gqk_b16_e1, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e1, Gqk_ub_e1, mlo_ub)
            Aqk_b16_e1 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e1, Gqk_ub_e1, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e1, Aqk[bb, s1 : s1 + BS, bh, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e1 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e1[BS : 2 * BS, :], Gkk_b16_e1)
            Akk_stk_b_e1 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e1 in T.serial(BS // BC):
                T.copy(Gkk_b16_e1[t_gather_e1 * BC : (t_gather_e1 + 1) * BC, t_gather_e1 * BC : (t_gather_e1 + 1) * BC], Akk_stk_b_e1[t_gather_e1 * BC : (t_gather_e1 + 1) * BC, :])
            Akk_ub_e1 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e1, Akk_stk_b_e1, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e1, Akk_ub_e1, msmall_ub)
            T.tile.mul(Akk_ub_e1, Akk_ub_e1, beta_b2d16_p1)
            Akk_b16_e1 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e1, Akk_ub_e1, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e1, Akk[bb, s1 : s1 + BS, bh, :])
            # ---- epi2 beta prep (E6: fills the gemm window).
            beta_1d_p2 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh, s2 : s2 + BS], beta_1d_p2)
            beta_ub_p2 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p2, beta_1d_p2, CAST_LOW2HIGH, BS)
            beta_b2d16_p2 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p2, beta_ub_p2, axis=1)
            # ---- gemm pair u2 (unit2 Phase 2, chain A).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e2[cid, 0 : BS, :], Qg_l1_c2)
            T.copy(Scratch_v2c_e2[cid, 2 * BS : 3 * BS, :], Kb_l1_c2)
            T.gemm_v0(
                Qg_l1_c2,
                Kb_l1_c2,
                Gqk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e2[cid, BS : 2 * BS, :], Ka_l1_c2)
            T.gemm_v0(
                Ka_l1_c2,
                Kb_l1_c2,
                Gkk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi2 (unit2 Phase 2/3, chain A). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_a, Scratch_c2v_e2[cid, 0 : BS, :])
            T.copy(Gkk_frag_a, Scratch_c2v_e2[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e2 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e2[cid, 0 : 2 * BS, :], C2V_b16_e2)
            Gqk_b16_e2 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e2[0 : BS, :], Gqk_b16_e2)
            Gqk_ub_e2 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e2, Gqk_b16_e2, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e2, Gqk_ub_e2, mlo_ub)
            Aqk_b16_e2 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e2, Gqk_ub_e2, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e2, Aqk[bb, s2 : s2 + BS, bh, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e2 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e2[BS : 2 * BS, :], Gkk_b16_e2)
            Akk_stk_b_e2 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e2 in T.serial(BS // BC):
                T.copy(Gkk_b16_e2[t_gather_e2 * BC : (t_gather_e2 + 1) * BC, t_gather_e2 * BC : (t_gather_e2 + 1) * BC], Akk_stk_b_e2[t_gather_e2 * BC : (t_gather_e2 + 1) * BC, :])
            Akk_ub_e2 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e2, Akk_stk_b_e2, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e2, Akk_ub_e2, msmall_ub)
            T.tile.mul(Akk_ub_e2, Akk_ub_e2, beta_b2d16_p2)
            Akk_b16_e2 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e2, Akk_ub_e2, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e2, Akk[bb, s2 : s2 + BS, bh, :])
            # ---- epi3 beta prep (E6: fills the gemm window).
            beta_1d_p3 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh, s3 : s3 + BS], beta_1d_p3)
            beta_ub_p3 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p3, beta_1d_p3, CAST_LOW2HIGH, BS)
            beta_b2d16_p3 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p3, beta_ub_p3, axis=1)
            # ---- gemm pair u3 (unit3 Phase 2, chain B).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e3[cid, 0 : BS, :], Qg_l1_c3)
            T.copy(Scratch_v2c_e3[cid, 2 * BS : 3 * BS, :], Kb_l1_c3)
            T.gemm_v0(
                Qg_l1_c3,
                Kb_l1_c3,
                Gqk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e3[cid, BS : 2 * BS, :], Ka_l1_c3)
            T.gemm_v0(
                Ka_l1_c3,
                Kb_l1_c3,
                Gkk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi3 (unit3 Phase 2/3, chain B). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_b, Scratch_c2v_e3[cid, 0 : BS, :])
            T.copy(Gkk_frag_b, Scratch_c2v_e3[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e3 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e3[cid, 0 : 2 * BS, :], C2V_b16_e3)
            Gqk_b16_e3 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e3[0 : BS, :], Gqk_b16_e3)
            Gqk_ub_e3 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e3, Gqk_b16_e3, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e3, Gqk_ub_e3, mlo_ub)
            Aqk_b16_e3 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e3, Gqk_ub_e3, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e3, Aqk[bb, s3 : s3 + BS, bh, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e3 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e3[BS : 2 * BS, :], Gkk_b16_e3)
            Akk_stk_b_e3 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e3 in T.serial(BS // BC):
                T.copy(Gkk_b16_e3[t_gather_e3 * BC : (t_gather_e3 + 1) * BC, t_gather_e3 * BC : (t_gather_e3 + 1) * BC], Akk_stk_b_e3[t_gather_e3 * BC : (t_gather_e3 + 1) * BC, :])
            Akk_ub_e3 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e3, Akk_stk_b_e3, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e3, Akk_ub_e3, msmall_ub)
            T.tile.mul(Akk_ub_e3, Akk_ub_e3, beta_b2d16_p3)
            Akk_b16_e3 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e3, Akk_ub_e3, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e3, Akk[bb, s3 : s3 + BS, bh, :])
            # ---- epi4 beta prep (E6: fills the gemm window).
            beta_1d_p4 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh1, s0 : s0 + BS], beta_1d_p4)
            beta_ub_p4 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p4, beta_1d_p4, CAST_LOW2HIGH, BS)
            beta_b2d16_p4 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p4, beta_ub_p4, axis=1)
            # ---- gemm pair u4 (unit4 Phase 2, chain A).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e4[cid, 0 : BS, :], Qg_l1_c4)
            T.copy(Scratch_v2c_e4[cid, 2 * BS : 3 * BS, :], Kb_l1_c4)
            T.gemm_v0(
                Qg_l1_c4,
                Kb_l1_c4,
                Gqk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e4[cid, BS : 2 * BS, :], Ka_l1_c4)
            T.gemm_v0(
                Ka_l1_c4,
                Kb_l1_c4,
                Gkk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi4 (unit4 Phase 2/3, chain A). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_a, Scratch_c2v_e4[cid, 0 : BS, :])
            T.copy(Gkk_frag_a, Scratch_c2v_e4[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e4 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e4[cid, 0 : 2 * BS, :], C2V_b16_e4)
            Gqk_b16_e4 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e4[0 : BS, :], Gqk_b16_e4)
            Gqk_ub_e4 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e4, Gqk_b16_e4, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e4, Gqk_ub_e4, mlo_ub)
            Aqk_b16_e4 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e4, Gqk_ub_e4, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e4, Aqk[bb, s0 : s0 + BS, bh1, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e4 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e4[BS : 2 * BS, :], Gkk_b16_e4)
            Akk_stk_b_e4 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e4 in T.serial(BS // BC):
                T.copy(Gkk_b16_e4[t_gather_e4 * BC : (t_gather_e4 + 1) * BC, t_gather_e4 * BC : (t_gather_e4 + 1) * BC], Akk_stk_b_e4[t_gather_e4 * BC : (t_gather_e4 + 1) * BC, :])
            Akk_ub_e4 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e4, Akk_stk_b_e4, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e4, Akk_ub_e4, msmall_ub)
            T.tile.mul(Akk_ub_e4, Akk_ub_e4, beta_b2d16_p4)
            Akk_b16_e4 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e4, Akk_ub_e4, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e4, Akk[bb, s0 : s0 + BS, bh1, :])
            # ---- epi5 beta prep (E6: fills the gemm window).
            beta_1d_p5 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh1, s1 : s1 + BS], beta_1d_p5)
            beta_ub_p5 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p5, beta_1d_p5, CAST_LOW2HIGH, BS)
            beta_b2d16_p5 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p5, beta_ub_p5, axis=1)
            # ---- gemm pair u5 (unit5 Phase 2, chain B).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e5[cid, 0 : BS, :], Qg_l1_c5)
            T.copy(Scratch_v2c_e5[cid, 2 * BS : 3 * BS, :], Kb_l1_c5)
            T.gemm_v0(
                Qg_l1_c5,
                Kb_l1_c5,
                Gqk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e5[cid, BS : 2 * BS, :], Ka_l1_c5)
            T.gemm_v0(
                Ka_l1_c5,
                Kb_l1_c5,
                Gkk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi5 (unit5 Phase 2/3, chain B). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_b, Scratch_c2v_e5[cid, 0 : BS, :])
            T.copy(Gkk_frag_b, Scratch_c2v_e5[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e5 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e5[cid, 0 : 2 * BS, :], C2V_b16_e5)
            Gqk_b16_e5 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e5[0 : BS, :], Gqk_b16_e5)
            Gqk_ub_e5 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e5, Gqk_b16_e5, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e5, Gqk_ub_e5, mlo_ub)
            Aqk_b16_e5 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e5, Gqk_ub_e5, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e5, Aqk[bb, s1 : s1 + BS, bh1, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e5 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e5[BS : 2 * BS, :], Gkk_b16_e5)
            Akk_stk_b_e5 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e5 in T.serial(BS // BC):
                T.copy(Gkk_b16_e5[t_gather_e5 * BC : (t_gather_e5 + 1) * BC, t_gather_e5 * BC : (t_gather_e5 + 1) * BC], Akk_stk_b_e5[t_gather_e5 * BC : (t_gather_e5 + 1) * BC, :])
            Akk_ub_e5 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e5, Akk_stk_b_e5, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e5, Akk_ub_e5, msmall_ub)
            T.tile.mul(Akk_ub_e5, Akk_ub_e5, beta_b2d16_p5)
            Akk_b16_e5 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e5, Akk_ub_e5, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e5, Akk[bb, s1 : s1 + BS, bh1, :])
            # ---- epi6 beta prep (E6: fills the gemm window).
            beta_1d_p6 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh1, s2 : s2 + BS], beta_1d_p6)
            beta_ub_p6 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p6, beta_1d_p6, CAST_LOW2HIGH, BS)
            beta_b2d16_p6 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p6, beta_ub_p6, axis=1)
            # ---- gemm pair u6 (unit6 Phase 2, chain A).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e6[cid, 0 : BS, :], Qg_l1_c6)
            T.copy(Scratch_v2c_e6[cid, 2 * BS : 3 * BS, :], Kb_l1_c6)
            T.gemm_v0(
                Qg_l1_c6,
                Kb_l1_c6,
                Gqk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e6[cid, BS : 2 * BS, :], Ka_l1_c6)
            T.gemm_v0(
                Ka_l1_c6,
                Kb_l1_c6,
                Gkk_frag_a,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi6 (unit6 Phase 2/3, chain A). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_a, Scratch_c2v_e6[cid, 0 : BS, :])
            T.copy(Gkk_frag_a, Scratch_c2v_e6[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e6 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e6[cid, 0 : 2 * BS, :], C2V_b16_e6)
            Gqk_b16_e6 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e6[0 : BS, :], Gqk_b16_e6)
            Gqk_ub_e6 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e6, Gqk_b16_e6, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e6, Gqk_ub_e6, mlo_ub)
            Aqk_b16_e6 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e6, Gqk_ub_e6, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e6, Aqk[bb, s2 : s2 + BS, bh1, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e6 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e6[BS : 2 * BS, :], Gkk_b16_e6)
            Akk_stk_b_e6 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e6 in T.serial(BS // BC):
                T.copy(Gkk_b16_e6[t_gather_e6 * BC : (t_gather_e6 + 1) * BC, t_gather_e6 * BC : (t_gather_e6 + 1) * BC], Akk_stk_b_e6[t_gather_e6 * BC : (t_gather_e6 + 1) * BC, :])
            Akk_ub_e6 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e6, Akk_stk_b_e6, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e6, Akk_ub_e6, msmall_ub)
            T.tile.mul(Akk_ub_e6, Akk_ub_e6, beta_b2d16_p6)
            Akk_b16_e6 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e6, Akk_ub_e6, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e6, Akk[bb, s2 : s2 + BS, bh1, :])
            # ---- epi7 beta prep (E6: fills the gemm window).
            beta_1d_p7 = T.alloc_shared((BS,), dtype=input_dtype)
            T.copy(BetaT[bb, bh1, s3 : s3 + BS], beta_1d_p7)
            beta_ub_p7 = T.alloc_shared((BS,), dtype=gate_dtype)
            T.tile.cast(beta_ub_p7, beta_1d_p7, CAST_LOW2HIGH, BS)
            beta_b2d16_p7 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.broadcast(beta_b2d16_p7, beta_ub_p7, axis=1)
            # ---- gemm pair u7 (unit7 Phase 2, chain B).
            # [relay-merge] explicit V2C page reads (user-tensor GM->L1);
            # ONE flag pair per unit tensor name covers all 3 reads
            # (Wait anchors the first, the rest follow mte2 in-order).
            T.copy(Scratch_v2c_e7[cid, 0 : BS, :], Qg_l1_c7)
            T.copy(Scratch_v2c_e7[cid, 2 * BS : 3 * BS, :], Kb_l1_c7)
            T.gemm_v0(
                Qg_l1_c7,
                Kb_l1_c7,
                Gqk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            T.copy(Scratch_v2c_e7[cid, BS : 2 * BS, :], Ka_l1_c7)
            T.gemm_v0(
                Ka_l1_c7,
                Kb_l1_c7,
                Gkk_frag_b,
                transpose_B=True,
                init=True,
                kL0Size=block_DK,
                fine_sync=(None, None),
            )
            # ---- epi7 (unit7 Phase 2/3, chain B). [bf16-C2V e2]
            # AIC-side: fixpipe fp32->bf16 DIRECT writes to the SAME user
            # tensor's two row-window pages (Gqk rows 0-63, Gkk rows 64-127)
            # -- one NAME per unit merges the C2V flag pair 2 -> 1 (Set after
            # the last write / Wait before the single merged V-side read).
            T.copy(Gqk_frag_b, Scratch_c2v_e7[cid, 0 : BS, :])
            T.copy(Gkk_frag_b, Scratch_c2v_e7[cid, BS : 2 * BS, :])
            # Aqk epi: merged 16KB bf16 read-back -> N12 row-split -> the
            # full-matrix mask path (bit-identical values incl. the NaN/Inf
            # propagation through the masked zero regions -- boundary
            # semantics preserved).
            C2V_b16_e7 = T.alloc_shared((2 * BS, BS), dtype=input_dtype)
            T.copy(Scratch_c2v_e7[cid, 0 : 2 * BS, :], C2V_b16_e7)
            Gqk_b16_e7 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e7[0 : BS, :], Gqk_b16_e7)
            Gqk_ub_e7 = T.alloc_shared((BS, BS), dtype=gate_dtype)
            T.tile.cast(Gqk_ub_e7, Gqk_b16_e7, CAST_LOW2HIGH, BS * BS)
            T.tile.mul(Gqk_ub_e7, Gqk_ub_e7, mlo_ub)
            Aqk_b16_e7 = T.alloc_shared((BS, BS), dtype=output_dtype)
            T.tile.cast(Aqk_b16_e7, Gqk_ub_e7, CAST_HIGH2LOW, BS * BS)
            T.copy(Aqk_b16_e7, Aqk[bb, s3 : s3 + BS, bh1, :])

            # Akk epi: row-split bf16 page + UB-side panel gather + the
            # (64,16) value-matrix path (beta applied after the gather -- the
            # (64,64) beta broadcast and the fp32 gather staging are gone).
            Gkk_b16_e7 = T.alloc_shared((BS, BS), dtype=input_dtype)
            T.copy(C2V_b16_e7[BS : 2 * BS, :], Gkk_b16_e7)
            Akk_stk_b_e7 = T.alloc_shared((BS, BC), dtype=input_dtype)
            for t_gather_e7 in T.serial(BS // BC):
                T.copy(Gkk_b16_e7[t_gather_e7 * BC : (t_gather_e7 + 1) * BC, t_gather_e7 * BC : (t_gather_e7 + 1) * BC], Akk_stk_b_e7[t_gather_e7 * BC : (t_gather_e7 + 1) * BC, :])
            Akk_ub_e7 = T.alloc_shared((BS, BC), dtype=gate_dtype)
            T.tile.cast(Akk_ub_e7, Akk_stk_b_e7, CAST_LOW2HIGH, BS * BC)
            T.tile.mul(Akk_ub_e7, Akk_ub_e7, msmall_ub)
            T.tile.mul(Akk_ub_e7, Akk_ub_e7, beta_b2d16_p7)
            Akk_b16_e7 = T.alloc_shared((BS, BC), dtype=output_dtype)
            T.tile.cast(Akk_b16_e7, Akk_ub_e7, CAST_HIGH2LOW, BS * BC)
            T.copy(Akk_b16_e7, Akk[bb, s3 : s3 + BS, bh1, :])

    return kernel


def _validate_chunk_intra_token_parallel_inputs(Q, K, GK, Beta, chunk_size, sub_chunk_size):
    B, S, H, DK = Q.shape
    assert Q.dim() == 4, f"Q must be 4-D (B, S, H, DK), got {tuple(Q.shape)}"
    assert K.shape == Q.shape and GK.shape == Q.shape, "Q/K/GK shapes must match"
    assert Beta.shape == (B, S, H), f"Beta shape {tuple(Beta.shape)} != {(B, S, H)}"
    assert chunk_size == 64 and sub_chunk_size == 16, "chunk_size=64 / sub_chunk_size=16 only"
    assert S % chunk_size == 0, f"S={S} must be a multiple of chunk_size={chunk_size} (only full chunks supported)"
    assert DK % 16 == 0, "fractal 16 alignment required (DK % 16 == 0)"
    assert DK <= 128, "DK <= 128 required (single-tile GEMM)"
    assert H % 16 == 0, "H must be a multiple of 16 (Beta row-block staging alignment)"
    assert H <= MAX_H, f"H={H} exceeds the Beta staging bound (H <= {MAX_H})"
    for t in (Q, K, GK, Beta):
        assert t.is_contiguous(), "inputs must be contiguous"
    assert Q.dtype == torch.bfloat16 and K.dtype == torch.bfloat16, "Q/K must be bfloat16"
    assert GK.dtype == torch.float32, "GK must be float32"
    assert Beta.dtype == torch.bfloat16, "Beta must be bfloat16"
    assert str(Q.device).startswith("npu"), "inputs must live on npu device"


_const_cache = {}  # (device, scale) -> (Mlo_scaled, Msmall) fp32 NPU constants


def _intra_constants(device, scale):
    """Host-precomputed value matrices for the intra-subchunk masks.

    Mlo_scaled[r, c] = scale * 1.0 on the same 16-block lower triangle
                       incl. the diagonal (blk(r) == blk(c) and r >= c),
                       else 0 -- the caller's ``scale`` is folded in on the
                       host (iter2): (x*s)*m == x*(s*m) bit-exact for the
                       0/1 masks in fp32, and the fused mask mul keeps the
                       Gqk C->V relay anchor a tile op.
    Msmall[r, m]      = 1.0 iff m < r % 16 (the strict mask applied AFTER
                       the (16,16) panel gather; replaces the (64,64)
                       Mstrict + (16,64) SelT pair of the pre-iter1
                       collapse-GEMM path)
    """
    key = (str(device), float(scale))
    if key not in _const_cache:
        BS, BC = 64, 16
        idx = torch.arange(BS)
        blk = idx // BC
        mlo = ((blk[:, None] == blk[None, :]) & (idx[:, None] >= idx[None, :])).float() * scale
        msmall = (idx[:, None] % BC > torch.arange(BC)[None, :]).float()
        _const_cache[key] = tuple(t.unsqueeze(0).npu() for t in (mlo, msmall))
    return _const_cache[key]


_v2c_scratch_cache = {}  # (device, total_blocks, block_DK) -> 8 V2C Scratch tensors


def _v2c_scratch(device, total_blocks, block_dk):
    """User-level GM staging for the relay-merge V2C legs (host side).

    ONE NAMED tensor per UNIT: the combinecv user-tensor sync pairing groups
    by tensor NAME per (name, direction) -- the 3 Qg/Ka/Kb slot writes of a
    unit share one name, so the whole unit costs ONE vec_to_cube pair (last
    V write -> first AIC read; the remaining AIC reads follow mte2 in-order
    behind the first, which is the only Wait-protected one). 8 units = 8
    pairs (vs 24 per-site workspace pairs); per-unit granularity keeps the
    AIC's first read of unit u gated only on unit u's gate (a single
    all-unit name would gate it on the LAST gate -- pipeline-dead). Each
    block writes only its own [cid] rows (cross-task in-flight slots never
    collide; the pass workspace per-block-slot design).
    """
    key = (str(device), total_blocks, block_dk)
    if key not in _v2c_scratch_cache:
        _v2c_scratch_cache[key] = [
            torch.empty((total_blocks, 192, block_dk), dtype=torch.bfloat16, device=device)
            for _ in range(8)
        ]
    return _v2c_scratch_cache[key]


_c2v_scratch_cache = {}  # (device, total_blocks) -> 8 merged C2V Scratch tensors


def _c2v_scratch(device, total_blocks):
    """User-level GM staging for the MERGED C2V relays (host side).

    ONE NAMED row-window tensor per UNIT: the AIC fixpipe writes the unit's
    Gqk and Gkk pages ([cid, 0:64, :] / [cid, 64:128, :]) into the SAME
    tensor name, so the combinecv user-tensor sync pairing (per (name,
    direction): last cube write -> first vec read) merges the unit's two
    C2V relays into ONE flag pair -- 16 -> 8 pairs. Per-unit granularity
    keeps unit u's read gated only on unit u's writes (a single all-unit
    name would gate epi0's read on epi7's write -- pipeline-dead, the D1
    lesson). The V side reads the whole 16KB slab in ONE contiguous DMA
    (probe_c2vm_p1-verified row-window geometry) and N12 row-splits it into
    the unchanged downstream buffers. Each block writes only its own [cid]
    rows (cross-task in-flight slots never collide; the pass workspace
    per-block-slot design). bf16: fixpipe fp32 -> bf16 direct (CAST_RINT).
    """
    key = (str(device), total_blocks)
    if key not in _c2v_scratch_cache:
        _c2v_scratch_cache[key] = [
            torch.empty((total_blocks, 128, 64), dtype=torch.bfloat16, device=device)
            for _ in range(8)
        ]
    return _c2v_scratch_cache[key]


def _pick_strip(S, max_strip=512):
    """Largest multiple of 16 <= max_strip that divides S (16-multiples keep
    the fp32 transpose H/W 32B-aligned and the bf16 write rows >= 32B).
    S is always a multiple of 64 (validated), so cand=16 always matches."""
    for cand in range(max_strip, 15, -16):
        if S % cand == 0:
            return cand
    raise AssertionError(f"no 16-multiple strip divides S={S}")


@tilelang.jit(pass_configs=pass_configs)
def _beta_transpose_fwd(B, S, H, STRIP):
    """E4 (deepopt): Beta (B, S, H) -> BetaT (B, H, S) as a TileLang kernel.

    Replaces the host torch transpose (169.6us on the representative shape)
    with ~14us. Task = (batch, 16-head group, token-strip), strip-major cid
    mapping so the concurrent wave reads far-apart 512B lines (N15).  The
    input read is a (strip, 16) 2D row window (16 heads * 2B = 32B rows, the
    DMA minimum burst); the output write is 16 whole rows of length strip
    into the exact (B, H, S) layout the main kernel already consumes (bit
    layout unchanged, main kernel untouched by iter4's consumer-side
    regression). UB: bf16 -> fp32 cast -> hardware T.tile.transpose
    (non-square support probe-verified bit-exact on 7 shapes; bf16 direct
    transpose would hit the documented scalar fallback) -> cast back
    (bf16->fp32->bf16 roundtrip is bit-exact).
    """
    HG = H // 16
    NS = S // STRIP
    total_blocks = B * HG * NS

    @T.prim_func
    def beta_transpose(
        Beta: T.Tensor((B, S, H), dtype="bfloat16"),  # type: ignore
        Out: T.Tensor((B, H, S), dtype="bfloat16"),  # type: ignore
    ):
        with T.Kernel(total_blocks, threads=1, is_npu=True) as (cid):
            ns = cid % NS
            bhg = cid // NS
            hg = bhg % HG
            b = bhg // HG
            s0 = ns * STRIP
            h0 = hg * 16

            in_ub = T.alloc_shared((STRIP, 16), dtype="bfloat16")
            inf_ub = T.alloc_shared((STRIP, 16), dtype="float32")
            outf_ub = T.alloc_shared((16, STRIP), dtype="float32")
            out_ub = T.alloc_shared((16, STRIP), dtype="bfloat16")

            T.copy(Beta[b, s0 : s0 + STRIP, h0 : h0 + 16], in_ub)
            T.tile.cast(inf_ub, in_ub, CAST_LOW2HIGH, STRIP * 16)
            T.tile.transpose(outf_ub, inf_ub)
            T.tile.cast(out_ub, outf_ub, CAST_HIGH2LOW, 16 * STRIP)
            T.copy(out_ub, Out[b, h0 : h0 + 16, s0 : s0 + STRIP])

    return beta_transpose


_betaT_kernel_cache = {}  # (B, S, H, strip) -> compiled transpose kernel


def _beta_transpose_stage(Beta):
    """Beta (B, S, H) -> BetaT (B, H, S) staging via the E4 kernel (cached)."""
    B, S, H = Beta.shape
    strip = _pick_strip(S)
    key = (B, S, H, strip)
    kernel = _betaT_kernel_cache.get(key)
    if kernel is None:
        kernel = _beta_transpose_fwd(B, S, H, strip)
        _betaT_kernel_cache[key] = kernel
    Out = torch.empty((B, H, S), dtype=torch.bfloat16, device=Beta.device)
    kernel(Beta, Out)
    return Out


# [micro_bundle] Compiler opt-ins for the MAIN kernel, enabled at its
# compilation only (each entry is an env-gated upstream patch that keeps the
# default global path byte-identical when unset -- the opt-in mechanism
# itself is the "default unchanged" guarantee). The env is set around the
# fwd(...) call (where the @tilelang.jit wrapper compiles on a cache miss)
# and restored immediately, so no other kernel compiled in the same process
# (the beta-transpose kernel here, or other operators) is affected.
_MAIN_KERNEL_OPTIN_ENVS = (
    # N5 (perf_tuning/nextgen/logs/N5_log.md): drop gemm_v0_fine's internal
    # per-mma PipeBarrier<PIPE_M> -- a scalar-side conservative wait whose
    # every data dependency is covered by the slot protocol + caller/pass
    # event pairs (64x64 mma gets no barrier in the official act-matmul /
    # catlass references either). Bitexact 8/8 + 500x stable upstream;
    # re-verified bitwise for THIS kernel by the micro-bundle round.
    "TL_ASCEND_GEMM_FINE_NO_MBAR",
    # N4 F-2 (perf_tuning/nextgen/logs/N4_log.md): same-pipe dependencies
    # (RAW/WAR/WAW within ONE pipe) rely on the pipe's architectural
    # in-order execution instead of a PipeBarrier drain. All PipeBarriers
    # the sync-insert pass emits for this kernel are same-pipe (M/FIX/MTE2/
    # V) conservative duplicates of the FIFO guarantee. Bitexact 8/8 +
    # 500x stable upstream; re-verified bitwise for THIS kernel by the
    # micro-bundle round. NOTE: this env does NOT enter the kernel cache
    # key (pass-level) -- same-source default/opt-in builds differ only
    # through a fresh compile (tests/benches run with disable_cache /
    # TILELANG_CLEAR_CACHE=1 per the round SOP).
    "TL_ASCEND_SYNC_NO_SAMEPIPE_BARRIER",
)


def _fetch_main_kernel(*args):
    """Compile/fetch the main kernel with the opt-in envs scoped to this call."""
    saved = {k: os.environ.get(k) for k in _MAIN_KERNEL_OPTIN_ENVS}
    try:
        for k in _MAIN_KERNEL_OPTIN_ENVS:
            os.environ[k] = "1"
        return chunk_intra_token_parallel_fwd(*args)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_chunk_intra_token_parallel(Q, K, GK, Beta, scale, chunk_size=64, sub_chunk_size=16, poison_outputs=True):
    """Validate, transpose Beta to (B, H, S) staging, allocate outputs and
    launch the kernel.

    The Beta transpose is the internal E4 TileLang kernel (deepopt; ~14us vs
    169.6us for the iter2 torch op on the representative shape) writing the
    same (B, H, S) layout the main kernel has consumed since iter2 -- the
    kernel reads a contiguous 64-element row per block instead of running the
    (64, H) compare/select/reduce extraction chain. Both kernels' device
    costs are reported alongside each other in perf_tuning logs.

    ``poison_outputs=True`` (the default, unchanged test contract) NaN-fills
    every output element before the launch so each test validates the
    kernel's write-every-element contract (masked zero regions included).
    ``poison_outputs=False`` allocates with torch.empty and skips the fills
    entirely -- the real-pipeline preallocated/reused-output scenario
    (~-104us wall on the representative shape, measured interleaved p50;
    the two ~80MiB fills cost ~104us of device+submit time). In that mode
    the CALLER owns the untouched-elements contract, which the kernel itself
    honors (the default path's full regression is the guarantee; the False
    path is verified bitwise-identical by probe_c2vm_p2).

    Host-orchestration note (c2vm round, measured): running the poison fills
    on a parallel torch.npu.Stream to overlap the ~14.2us transpose is a NET
    LOSS on this stack (+69us vs serial: the stream ctx switch alone costs
    ~68.5us host) and an event-based dual sync adds +34us -- both probed and
    DROPPED (bisect_c2vm_e2*.py); the fills stay on the launch stream in
    program order.
    """
    _validate_chunk_intra_token_parallel_inputs(Q, K, GK, Beta, chunk_size, sub_chunk_size)
    B, S, H, DK = Q.shape
    BetaT = _beta_transpose_stage(Beta)
    kernel = _fetch_main_kernel(
        B,
        S,
        H,
        DK,
        scale,
        chunk_size,
        sub_chunk_size,
        "bfloat16",
        "bfloat16",
        "float32",
        "float32",
    )
    mlo, msmall = _intra_constants(Q.device, scale)
    if poison_outputs:
        Aqk = torch.full((B, S, H, chunk_size), float("nan"), dtype=torch.bfloat16, device=Q.device)
        Akk = torch.full((B, S, H, sub_chunk_size), float("nan"), dtype=torch.bfloat16, device=Q.device)
    else:
        Aqk = torch.empty((B, S, H, chunk_size), dtype=torch.bfloat16, device=Q.device)
        Akk = torch.empty((B, S, H, sub_chunk_size), dtype=torch.bfloat16, device=Q.device)
    num_chunks = S // chunk_size
    num_quads = (num_chunks + 3) // 4
    total_blocks = num_quads * B * (H // 2)
    scratch = _c2v_scratch(Q.device, total_blocks)
    scratch_v2c = _v2c_scratch(Q.device, total_blocks, DK)
    kernel(Q, K, GK, BetaT, Aqk, Akk, mlo, msmall, *scratch, *scratch_v2c)
    torch.npu.synchronize()
    return Aqk, Akk


def _to_chunks(x, n_c):
    """(B, S, H, D) -> (B*H*n_c, 64, D) chunk-major (CPU-side golden helper)."""
    B, H = x.shape[0], x.shape[2]
    D = x.shape[3] if x.dim() == 4 else 1
    if x.dim() == 4:
        return x.view(B, n_c, 64, H, D).permute(0, 3, 1, 2, 4).reshape(B * H * n_c, 64, D)
    return x.view(B, n_c, 64, H).permute(0, 3, 1, 2).reshape(B * H * n_c, 64)


def _from_chunks(x, B, H, n_c, last):
    """(B*H*n_c, 64, last) -> (B, S, H, last) (CPU-side golden helper)."""
    return x.view(B, H, n_c, 64, last).permute(0, 2, 3, 1, 4).reshape(B, n_c * 64, H, last).contiguous()


def golden_chunk_intra_token_parallel(Q, K, GK, Beta, scale, chunk_size=64, sub_chunk_size=16):
    """Pure-PyTorch fp32 golden (CPU) of the reference per-pair semantics.

    Implements the LITERAL per-pair gate ``2^(G_i - G_j)`` -- no g0
    factorization, so it stays an independent implementation that validates
    the kernel's GEMM factorization (design.md 9.1). The Akk gather follows
    the per-token semantics ``Akk[s, d = j - i_ts]`` directly (equivalent to
    the kernel's SelT collapse). Blocks are processed in batches to keep the
    (n, 64, 64, DK) per-pair gate tensor within a bounded memory footprint.
    """
    B, S, H, DK = Q.shape
    BS, BC = chunk_size, sub_chunk_size
    n_c = S // BS
    Qc = _to_chunks(Q.float(), n_c)
    Kc = _to_chunks(K.float(), n_c)
    Gc = _to_chunks(GK.float(), n_c)
    Bc = _to_chunks(Beta.float(), n_c)
    N = Qc.shape[0]

    idx = torch.arange(BS)
    blk = idx // BC
    same_blk = blk[:, None] == blk[None, :]
    Mlo = (same_blk & (idx[:, None] >= idx[None, :])).float()
    Mstrict = (same_blk & (idx[:, None] > idx[None, :])).float()

    Aqk_o = torch.empty(N, BS, BS, dtype=torch.float32)
    Akk_o = torch.zeros(N, BS, BC, dtype=torch.float32)
    # Batch size: bound the (nb, BS, BS, DK) fp32 gate + product temporaries
    # to a few hundred MB (representative DK=128 case: nb=128 -> ~512MB peak).
    nb = max(1, min(N, (256 * 1024 * 1024) // (BS * BS * DK * 4)))
    for i in range(0, N, nb):
        j = min(i + nb, N)
        q, k, g = Qc[i:j], Kc[i:j], Gc[i:j]
        # Literal per-pair gate: gate[r, c, k] = 2^(G[r, k] - G[c, k]).
        gate = torch.exp2(g.unsqueeze(2) - g.unsqueeze(1))  # (n, BS, BS, DK)
        Gqk = (q.unsqueeze(2) * gate).mul_(k.unsqueeze(1)).sum(-1)
        Gkk = (k.unsqueeze(2) * gate).mul_(k.unsqueeze(1)).sum(-1)
        del gate
        Aqk_o[i:j] = Gqk.mul_(Mlo).mul_(scale)
        Akk_raw = Gkk.mul_(Mstrict)
        Akk_raw.mul_(Bc[i:j].unsqueeze(-1))
        # Gather each 16-token sub-chunk panel to its relative columns.
        for t in range(BS // BC):
            sl = slice(t * BC, (t + 1) * BC)
            Akk_o[i:j, sl, :] = Akk_raw[:, sl, sl]
    return (
        _from_chunks(Aqk_o, B, H, n_c, BS).to(Q.dtype),
        _from_chunks(Akk_o, B, H, n_c, BC).to(Q.dtype),
    )


def generate_chunk_intra_token_parallel_inputs(B, S, H, DK, seed=0, chunk_size=64, sub_chunk_size=16, deep_decay_target=None):
    """Realistic KDA-style CPU inputs with a controlled value domain:
    unit-norm q/k rows (|Gqk|, |Gkk| <= 1 before gating), sigmoid beta in
    (0, 1) and a logsigmoid chunk-local cumsum gate (natural-log domain;
    the kernel consumes it as 2^x per the migration contract).

    When ``deep_decay_target`` is set, the random gate is replaced by the
    deterministic linear construction ``gate[s] = -target * (s % 64) / 63``
    (identical across channels, heads and chunks), exercising the A-side
    underflow / B-side 2^target regime while staying inside the safety band
    ``max|g0 - GK| = target <= 110``. Do NOT build deep-decay inputs by
    biasing a random gate (shift-style): random per-channel accumulations
    can exceed the band, turning the kernel's factorized B-side gate into
    inf/NaN while the per-pair golden stays finite -- a false failure.
    """
    torch.manual_seed(seed)
    n_c = S // chunk_size

    q = torch.randn(B, S, H, DK, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True)
    k = torch.randn(B, S, H, DK, dtype=torch.float32)
    k = k / k.norm(dim=-1, keepdim=True)
    if deep_decay_target is None:
        gate = F.logsigmoid(torch.randn(B, S, H, DK, dtype=torch.float32))
        gate = gate.view(B, n_c, chunk_size, H, DK).cumsum(dim=2).view(B, S, H, DK)
    else:
        assert deep_decay_target <= 110, "deep_decay_target must stay inside the value-domain safety band (<= 110)"
        lin = -float(deep_decay_target) * torch.arange(chunk_size, dtype=torch.float32) / 63.0
        gate = lin.view(1, 1, chunk_size, 1, 1).expand(B, n_c, chunk_size, H, DK).contiguous().view(B, S, H, DK)
    beta = torch.sigmoid(torch.randn(B, S, H, dtype=torch.float32))

    return (
        q.to(torch.bfloat16),
        k.to(torch.bfloat16),
        gate,
        beta.to(torch.bfloat16),
    )


def get_precision(dtype):
    fp_table = {
        "float16": (2**-14, 2**-9, 1e-1, 0.99),
        "bfloat16": (2**-10, 2**-6, 1e0, 0.99),
        "float32": (2**-16, 2**-10, 1e-2, 0.99),
    }
    if dtype in {"int8", "int16", "int32", "int64", "uint8"}:
        return (0.0, 0.0, 0.0, 1.0)
    return fp_table.get(dtype, (2**-14, 2**-9, 1e-1, 0.99))


def check_precision(actual, golden, dtype):
    """Dual-gate mixed tolerance: (passed, matched_ratio, max_abs_error).

    Structural NaN/Inf masks must match; the tolerance applies only on the
    finite positions (per tilelang-op-develop coding-conventions 5.1).
    """
    atol, rtol, max_abs_limit, required_ratio = get_precision(dtype)
    if dtype in {"int8", "int16", "int32", "int64", "uint8"}:
        exact = bool((actual == golden).all().item())
        return exact, 1.0 if exact else 0.0, 0.0
    a = actual.float()
    g = golden.float()
    nan_a, nan_g = torch.isnan(a), torch.isnan(g)
    inf_a, inf_g = torch.isinf(a), torch.isinf(g)
    special_ok = bool(((nan_a == nan_g) & (inf_a == inf_g)).all().item())
    finite = torch.isfinite(a) & torch.isfinite(g)
    if not finite.any():
        return special_ok, 1.0 if special_ok else 0.0, 0.0
    abs_err = (a - g).abs()[finite]
    ref = g[finite]
    max_abs = abs_err.max().item()
    matched_ratio = (abs_err <= (atol + rtol * ref.abs())).float().mean().item()
    passed = special_ok and matched_ratio >= required_ratio and max_abs <= max_abs_limit
    return passed, matched_ratio, max_abs


if __name__ == "__main__":
    tilelang.disable_cache()
    torch.manual_seed(0)
    B, S, H, DK = 1, 128, 16, 128
    Q, K, GK, Beta = generate_chunk_intra_token_parallel_inputs(B, S, H, DK, seed=0)
    Aqk, Akk = run_chunk_intra_token_parallel(Q.npu(), K.npu(), GK.npu(), Beta.npu(), 1.0)
    Aqk_ref, Akk_ref = golden_chunk_intra_token_parallel(Q, K, GK, Beta, 1.0)
    ok = True
    for name, out, ref in (("Aqk", Aqk.cpu(), Aqk_ref), ("Akk", Akk.cpu(), Akk_ref)):
        passed, ratio, max_abs = check_precision(out, ref, "bfloat16")
        print(
            f"{name}: [PRECISION_{'PASS' if passed else 'FAIL'}] "
            f"shape={tuple(out.shape)} matched_ratio={ratio:.4f} max_abs_error={max_abs:.3e}"
        )
        ok = ok and passed
    sys_exit = 0 if ok else 1
    raise SystemExit(sys_exit)
