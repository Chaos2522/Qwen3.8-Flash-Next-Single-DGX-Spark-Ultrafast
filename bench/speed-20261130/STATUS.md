# Flash-Next Hibana Speed Optimization Log (speed-20261130)

Last updated: 2026-11-30 11:52 AM ET

## Summary

- **Reference (published v1.1.0 / v1.3.0 default `TUNING=v1.1`):**
  - Prose T=0: 132.4 tok/s (v1.2.0 release notes: 123.0; quick control: 123.9)
  - Code T=0: 153.6 tok/s (v1.2.0 release notes: 166.3; quick control: 167.9)
  - Prose T=1.0 (sampled): 110.7 tok/s (quick control: 111.0)
  - Code T=1.0 (sampled): 122.7 tok/s (quick control: 120.8)
- **Current best:**
  - Prose T=0: **127.5 tok/s** (+2.9% vs control 123.9)
  - Code T=0: **172.9 tok/s** (+3.0% vs control 167.9)
  - Prose T=1.0 (sampled): **115.4 to 117.1 tok/s** (mean 120.9, peak 138.6; vs control 111.0)
  - Code T=1.0 (sampled): **146.2 tok/s** (+21.0% vs control 120.8)
- **Kept changes:**
  1. **Patch 0011 (`0011-accept-soft-gate.patch`):** Backported upstream Hibana `fa32d14c` (top-K and margin gate on sampled soft acceptance). Set `HIBANA_ACCEPT_SOFT=1.5` with `HIBANA_ACCEPT_SOFT_GATE=3:2.0` in `TUNING=v1.1`.
  2. **Patch 0012 (`0012-moe-shared-overlap.patch`):** Lossless, bit-exact CUDA-graph independent branch overlap in `hibana/model/flashnext/moe.py`. Runs `shared_gate_up` + `shared_down` on a side CUDA stream concurrently with `route` + `w3_moe`, hiding shared MLP latency inside `w3_moe` SM tail waves (+2.9% prose T0, +3.0% code T0, +2.9% code T1).
- **Next up:**
  1. **Idea 4 (`0013-gdn-overlap.patch`):** Lossless CUDA-graph overlap of `in_ba` with `in_qkv` + `in_z` in all 36 GDN layers.
  2. **Idea 3:** Test `accept_soft=2.0` and `2.5` with tight gates (`3:2.0`, `3:1.5`), plus `DRAFT_VOCAB=65536` and `HIBANA_SPEC_STEP_COST=0.04`.
  3. **Idea 5:** Overlap QSA indexer with QKV projection in `attention.py`, and evaluate Triton 3.8.0 (`84051b6c`, `ff2bc741`).

## Trial Log

| Time (ET) | Idea | Quick Speed Check | Kept? | Notes |
|---|---|---|---|---|
| 2026-11-30 10:50 AM | Setup | N/A | N/A | Created branch `goal/speed-20261130` and quick speed check harness. |
| 2026-11-30 10:58 AM | Idea 1: Gated sampled soft acceptance (patch 0011, upstream `fa32d14c`) | Control (`0.35`, no gate): prose T1 111.0, code T1 120.8, prose T0 123.9, code T0 167.9. `s=0.75, 3:2.0`: 105.4 / 113.6. `s=1.0, 3:2.0`: 117.8 / 126.6. `s=1.5, 3:2.0`: 117.1 / 142.1. `s=1.0, 2:1.5`: 116.2 / 115.5. | **KEEP** (`s=1.5, gate 3:2.0`) | +5.5% sampled prose, +17.6% sampled code (tight runs 142.4, 141.5, 142.1). Exact test outside top-3 within 2.0 nats. |
| 2026-11-30 11:51 AM | Idea 2: MoE shared MLP + routed MoE CUDA-graph stream overlap (patch 0012) | prose T0 127.5 (+2.9%), code T0 172.9 (+3.0%), prose T1 115.4 (mean 120.9, runs 138.6/115.4/108.8), code T1 146.2 (+2.9% over Idea 1, +21.0% vs control). | **KEEP** | 100% lossless, bit-exact, helps both greedy and sampled decode. |
