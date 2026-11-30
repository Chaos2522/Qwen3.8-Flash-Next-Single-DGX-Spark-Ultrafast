# Flash-Next Hibana Speed Optimization Log (speed-20261130)

Last updated: 2026-11-30 12:19 PM ET

## Summary

- **Reference (published v1.1.0 / v1.3.0 default `TUNING=v1.1`):**
  - Prose T=0: 132.4 tok/s (v1.2.0 release notes: 123.0; quick control: 123.9)
  - Code T=0: 153.6 tok/s (v1.2.0 release notes: 166.3; quick control: 167.9)
  - Prose T=1.0 (sampled): 110.7 tok/s (quick control: 111.0)
  - Code T=1.0 (sampled): 122.7 tok/s (quick control: 120.8)
- **Current best:**
  - Prose T=0: **127.5 tok/s** (+2.9% vs control 123.9)
  - Code T=0: **172.9 tok/s** (+3.0% vs control 167.9)
  - Prose T=1.0 (sampled): **140.5 tok/s** (+26.6% vs control 111.0; runs 140.5, 113.5, 142.1)
  - Code T=1.0 (sampled): **143.2 to 146.2 tok/s** (+18.5% to +21.0% vs control 120.8; peak 168.0)
- **Kept changes:**
  1. **Patch 0011 (`0011-accept-soft-gate.patch`):** Backported upstream Hibana `fa32d14c` (top-K and margin gate on sampled soft acceptance). Set `HIBANA_ACCEPT_SOFT=2.0` with `HIBANA_ACCEPT_SOFT_GATE=3:2.0` in `TUNING=v1.1`.
  2. **Patch 0012 (`0012-moe-shared-overlap.patch`):** Lossless, bit-exact CUDA-graph independent branch overlap in `hibana/model/flashnext/moe.py`. Runs `shared_gate_up` + `shared_down` on a side CUDA stream concurrently with `route` + `w3_moe`, hiding shared MLP latency inside `w3_moe` SM tail waves.
- **Next up:**
  1. **Idea 5 (`0014-mtp-overlap.patch`):** Lossless CUDA-graph side-stream overlap inside the MTP draft head (`fc_e` with `fc_h`, and MTP `shared_mlp` with `w3_moe`), which runs 5 to 8 times per round at M=1.
  2. **Idea 6:** Test `DRAFT_VOCAB=65536` vs `98304` and `HIBANA_SPEC_STEP_COST=0.04` vs `0.055`.
  3. **Idea 7:** Evaluate Triton 3.8.0 (`84051b6c`, `ff2bc741`) and QSA indexer + QKV overlap.

## Trial Log

| Time (ET) | Idea | Quick Speed Check | Kept? | Notes |
|---|---|---|---|---|
| 2026-11-30 10:50 AM | Setup | N/A | N/A | Created branch `goal/speed-20261130` and quick speed check harness. |
| 2026-11-30 10:58 AM | Idea 1: Gated sampled soft acceptance (patch 0011, upstream `fa32d14c`) | Control (`0.35`, no gate): prose T1 111.0, code T1 120.8, prose T0 123.9, code T0 167.9. `s=1.5, 3:2.0`: 117.1 / 142.1. | **KEEP** | +5.5% sampled prose, +17.6% sampled code. Exact test outside top-3 within 2.0 nats. |
| 2026-11-30 11:51 AM | Idea 2: MoE shared MLP + routed MoE CUDA-graph stream overlap (patch 0012) | prose T0 127.5 (+2.9%), code T0 172.9 (+3.0%), prose T1 115.4 (mean 120.9), code T1 146.2 (+21.0% vs control). | **KEEP** | 100% lossless, bit-exact, helps both greedy and sampled decode. |
| 2026-11-30 12:17 PM | Idea 4: GDN `in_ba` + `in_qkv`/`in_z` CUDA-graph overlap (`0013-gdn-overlap.patch`) | prose T0 128.1, code T0 172.2, prose T1 121.9, code T1 135.5. | **SKIP** | Within noise on deterministic T0 (+0.5% prose, -0.4% code); `in_ba` is too small to matter. |
| 2026-11-30 12:18 PM | Idea 3: Higher gated `accept_soft` (`2.0` at `3:2.0`, `2.0` at `3:1.5`, `2.5` at `3:1.5`) | `s=2.0, 3:2.0`: prose T1 **140.5** (+26.6% vs control), code T1 **143.2** (peak 168.0). `s=2.0, 3:1.5`: 114.1 / 136.8. `s=2.5, 3:1.5`: 135.0 / 128.0. | **KEEP** (`s=2.0, gate 3:2.0`) | Big sampled prose jump (140.5 vs 111.0) with exact test outside top-3 within 2.0 nats. |
| 2026-11-30 12:44 PM | Idea 5: MTP draft head side-stream overlap (`0014-mtp-overlap.patch`) | prose T0 127.3, code T0 173.3, prose T1 119.6 (peak 151.3), code T1 136.7. | **SKIP** | Flat on deterministic T0 (+0.2% code, -0.2% prose); only 1 layer per draft step. |
| 2026-11-30 12:46 PM | Idea 6a: `HIBANA_DRAFT_VOCAB=65536` | prose T0 122.0, code T0 148.2, prose T1 119.7, code T1 144.5. | **SKIP** | Regressed deterministic prose T0 (-4.3%) and code T0 (-14.3%) due to OOV drafts. |
| 2026-11-30 12:48 PM | Idea 6b: `HIBANA_SPEC_STEP_COST=0.038` | prose T0 **145.2** (+13.9%), code T0 148.7 (-14.0%), prose T1 135.8, code T1 129.8. | **SKIP** (test `0.045` next) | Huge prose T0 gain (+13.9%) but over-drafted code T0; testing `0.045` and `0.050` next. |
