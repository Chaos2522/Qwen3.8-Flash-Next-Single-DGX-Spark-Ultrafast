# Flash-Next v1.5 Speed & Quality Optimization Log (v15-speed)

Started: 2026-11-30 8:28 PM ET
Base: `v1.4.0` (`origin/main` `02d303e`, image `hibana-flashnext-vision:d474b74d-v20`)
Branch: `goal/v15-speed-20261130`

## Reference (v1.4.0 interleaved A/B)
- Prose T=0: **144.1 tok/s**
- Code T=0: **164.2 tok/s**
- Image prose T=0: **118.4 tok/s**
- Prose T=1.0 (sampled): **109.0 tok/s**
- Code T=1.0 (sampled): **123.4 tok/s**
- 4 requests T=0: **337.4 tok/s**
- `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0` c=8: **297.7 tok/s**
- `tool-eval-bench` v3.1 (hardmode, no-think, seed 42): **86** (179/208, median turn 651.8 ms)

## Trial Log

| Time (ET) | Idea | Result | Decision | Notes |
|---|---|---|---|---|
| 2026-11-30 8:34 PM | T1: `HIBANA_MTP_TOPK` = 8, 6, 4 (draft-only MTP MoE top-k reduction) | k=10 ctrl: 146.6 / 165.6 (T0), 112.6 / 115.2 (T1). k=8: 148.2 / 149.3 / 101.5 / 103.2. k=6: 148.6 / 152.8 / 119.6 / 114.1. k=4: 118.9 / 154.7 / 107.6 / 105.2. | **SKIP** | Distilled MTP head expects top-10; lower k hurt code T0 acceptance (-7.7% to -9.8%). |
| 2026-11-30 8:39 PM | T2: Tight gated soft acceptance sweep (`2:1.0` at `s=0.8/1.0/1.2`, `3:1.2` at `s=0.7/0.9`) + Issue #24 loop check on `s=1.2, 2:1.0` | Speed: `s=1.2, 2:1.0` prose T1 124.4, code T1 128.6. Loop test: 4/5 reasoning deg (2 guards, 1 length; 0 content deg), 5/5 chain_b correct. | **SKIP** | Even with strict `2:1.0` gate, `s=1.2` still increases reasoning repetition loops (4/5 vs 1/5 ref). Keep `s=0.35`. |
| 2026-11-30 8:49 PM | T3: `w3_moe` `gemm_decode_nw` microbench: all 9 `(NW1, NW2)` combos + 3-stage prefetch | Default `(2, 2)` 2-stage is fastest (160.6-167.0 us/layer = 7.7-8.0 ms/verify); 3-stage was 172.7 us (+0.27 ms); `pairs_bf16=True` was -0.21 ms. | **SKIP (NW/ST3)** | Keep `(2,2)` 2-stage; testing `pairs_bf16=True` next (T4). |
| 2026-11-30 8:55 PM | T4: `pairs_bf16=True` in `moe.py` (halves pair buffer 44->22 MB) | ctrl: prose T0 146.6, code T0 165.0, prose T1 119.6, code T1 119.2. T4: prose T0 137.8 (-6%), code T0 174.2 (+5.6%), prose T1 110.1, code T1 124.4. | **SKIP** | Not bit-exact (BF16 rounding shifted greedy trajectories); hurt prose T0/T1. |
| 2026-11-30 8:59 PM | T5: MTP `_fuse` + `_moe` side-stream CUDA-graph overlap | ctrl: prose T0 146.4, code T0 164.8. T5: prose T0 146.7 (+0.2%), code T0 164.6 (-0.1%). | **SKIP** | Flat (within +/-0.2%); MTP is only 1 layer. |
| 2026-11-30 9:06 PM | T7: Moderate `accept_soft` (0.50, 0.60, 0.70) with `gate 3:2.0` + Issue #24 loop check on `s=0.65, 3:2.0` | Speed: `0.60`: 127.5 / 118.8; `0.70`: 124.8 / 130.0. Loop test (`0.65`): 3/5 clean 300, 2/5 deg (1 reasoning, 1 content+reasoning, 2 guards), 5/5 chain_b correct (234.6 tok/s). | **SKIP** | 1 content degeneration + 2 guards on `list_a` (vs 0 content deg on `s=0.35`); keep `s=0.35`. |
| 2026-11-30 9:22 PM | T10: `DRAFT_VOCAB` sweep (98304 vs 81920 vs 73728) | 98304: 146.2 / 165.4 (T0). 81920: 145.9 / 164.4 (T0). 73728: 146.4 / 164.9 (T0). | **SKIP** | Flat on deterministic T0; 98304 keeps better non-English/code coverage. |
| 2026-11-30 9:34 PM | T11: `s=0.55, gate 3:2.0` on Issue #24 loop & 60-step chain test | `list_a`: 4/5 reasoning deg (1 length, 0 guards, 0 content deg); `chain_b`: 5/5 correct (1 reasoning deg). | **SKIP** | Still increases reasoning repetition vs `s=0.35`. Keeping `s=0.35` ceiling; pivoting to 100% lossless round-time wins. |
| 2026-11-30 9:37 PM | T12: `torch.profiler` top-25 CUDA kernels across 5 real `v1.4.0` decode rounds | Found `cutlass_80_wmma_tensorop_bf16` + `splitKreduce` = 11.58 ms / 6 = **1.93 ms/round (5.04%)** for `moe.router` (48x) + `gdn.in_ba` (36x), plus `fp8_gemv_kernel` = 2.31 ms/round in MTP. | **INFO** | Pinpointed two huge lossless targets: BF16 small-M router/`in_ba` GEMM and MTP FP8 linears. |
| 2026-11-30 9:41 PM | T13: Pack MTP `attn.qkv`, `attn.o`, `shared_gate_up`, `shared_down` to W3 (keep `fc_e`/`fc_h` FP8) | prose T0 115.7 (vs 146.8), code T0 109.9 (vs 165.9), prose T1 99.2, code T1 95.2. | **SKIP** | Uncalibrated W3 on MTP attention hurt draft acceptance sharply. |
| 2026-11-30 9:46 PM | T14: Custom BF16 small-M GEMM (`bf16_smallm.cu`) for `moe.router` and `gdn.in_ba` | Warm L2: cuBLAS 6.39 us vs custom 13.60 us on `9x512x2560`; cuBLAS 10.70 us vs custom 12.23 us on `9x64x2560`. | **SKIP** | cuBLAS Tensor Core WMMA beats non-TC warp GEMV. |
| 2026-11-30 9:58 PM | T15-T16: `hyper_mix` 1x N-tiling + PDL, and per-32-group `mma.m16n8k32.e4m3` (`v6`/`v7`) | DEF_2x_sk8_bf16 cold-L2: 38.9 us/call (3.81 ms/verify, 168 GB/s). 1x+PDL: 40.4 us. `v7_e4m3_u4_g32`: 46.5 us (quant launch + 8 shuffles; `mean_err=3e-6`). | **SKIP** | Pivoting to T17: pre-packed zero-shuffle coalesced `uint4` layout for `hyper_mix_tc` (100% bit-exact!). |
| 2026-11-30 10:40 PM | T17 (KEEP #1, Patch 0017): Pre-packed zero-shuffle coalesced `uint4` `hyper_mix_tc` v4 (`kSplitK=8`, 4x N-tiling on `up`) | Cold-L2: `39.53 -> 33.42 us/call` (`-0.60 ms/verify`, 196.1 GB/s). Exactness: **5/5 BYTE-IDENTICAL** vs v1.3.0. `quick_speed`: prose T0 **148.9** (peak **151.1**, vs ctrl 142.1), code T0 **167.9** (peak **169.9**, vs ctrl 164.8). `bench.py`: prose T1.0 **117.5** (+7.8% vs v1.4.0 109.0), code T1.0 **132.1** (+7.1% vs 123.4), 4-req T0 **388.7** (+15.2% vs 337.4), 4-req T1.0 **230.6** (+10.4% vs 208.9). `tools/check.py`: all pass (213.2 tok/s). | **KEEP #1** | Shipped in `patches/0017-hyper-mix-prepack.patch` (`d474b74d-v21`). 100% bit-exact, zero quality impact. |
| 2026-11-30 10:53 PM | T18: Pre-packed BF16 small-M TC GEMM (`bf16_smallm_tc.cu`) on `moe.router` and `gdn.in_ba` | Microbench faster (router 15.2->13.0 us, in_ba 11.3->3.3 us), but live `quick_speed` dropped to 131/137 (both) and 140.9/152.6 (`in_ba` only) vs `v21` 148.1/167.4. | **SKIP** | 8-warp FP32 reduction order differed by 1 ULP from cuBLAS and nudged routing/GDN trajectories. |
| 2026-11-30 11:00 PM | T19: `w3.py` `SPLITS` overrides for `gdn.in_qkv` (2), `attn.qkv` (1), `gdn.in_z` (5) | Cold-L2 microbench saved +0.358 ms/verify, but live `quick_speed` dropped to 123.1/155.4 vs `v21` 148.6/167.8. | **SKIP** | Changing split-K count changed FP32 reduction order by 1 ULP, shifting `MOE_BUDGET` routing boundaries. Golden rule: preserve exact 0-ULP reduction order. |
| 2026-11-30 11:06 PM | T20: Contiguous interleaved prepack + `float4` partials on `hyper_mix_tc` (0 ULP vs v21) | `v21_prepack`: 32.05 us (204.5 GB/s); `T20_contig`: 32.44 us (202.0 GB/s), `max_err=0.0`. | **SKIP** | `v21_prepack` is already faster (204.5 GB/s). |
| 2026-11-30 11:10 PM | T21: Target `lm_head` W2 shortlist + FP8 rescore32/64 microbench | `w3`: 1.135 ms; `w2+rescore32`: 0.906 ms (-0.23 ms); `w2+rescore64`: 0.940 ms (-0.20 ms). | **SKIP** | Net saving <0.15 ms after scattering into `[M, 248320]` for `device_accept`/`sampled_verify`. |
| 2026-11-30 11:24 PM | A/B Verification (`v20` vs `v21`, 2 interleaved `bench.py` rounds each) | Pooled medians (`v20 -> v21`): prose T0 `144.6 -> 146.2 (+1.1%, peaks 149.8/150.1)`, code T0 `163.1 -> 164.8 (+1.0%, peaks 168.5/169.3)`, img T0 `120.2 -> 120.8 (+0.5%)`, img T1 `89.8 -> 92.8 (+3.4%)`, 4-req T1 `210.1 -> 212.4 (+1.1%)`. | **VERIFIED** | Clean, consistent +1.0% to +1.1% win on every deterministic workload with 5/5 byte-exactness. |
| 2026-11-30 11:30 PM | T22: Extend `hyper_mix_tc_prepack` to `M=17..48` (`MT=2, 3`) for 4-req / 8-req batches | Microbench vs unfused FP8 fallback: `M=20`: 45.8 vs 45.6 us; `M=32`: 58.5 vs 51.0 us; `M=40`: 79.2 vs 52.3 us. | **SKIP** | Register/smem pressure at `MT=2, 3`; cuBLAS FP8 stays faster above `M=16`. |
| 2026-11-30 11:34 PM | T23: 2-stage software pipelining on `hyper_mix_cuda.cu` (`M=1` MTP path, 0 ULP) | `v2_orig`: 32.88 us; `v2_pipe`: 32.68 us (-0.004 ms/round, `max_err=0.0`). | **SKIP** | Flat (-0.004 ms/round). |
| 2026-11-30 11:37 PM | T24: `_inject_norm_kernel` fused GEMV vs cuBLAS microbench | `fused_gemv_inside`: 3.91 us (0.368 ms/verify) vs `cublas_then_norm`: 5.72 us (0.537 ms/verify). | **SKIP** | Already optimal. |
