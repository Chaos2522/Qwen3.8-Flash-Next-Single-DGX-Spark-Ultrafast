# Flash-Next Hibana Speed Optimization Log (speed-20261130)

Last updated: 2026-11-30 10:59 AM ET

## Summary

- **Reference (published v1.1.0 / v1.3.0 default `TUNING=v1.1`):**
  - Prose T=0: 132.4 tok/s (v1.2.0 release notes: 123.0; quick control: 123.9)
  - Code T=0: 153.6 tok/s (v1.2.0 release notes: 166.3; quick control: 167.9)
  - Prose T=1.0 (sampled): 110.7 tok/s (quick control: 111.0)
  - Code T=1.0 (sampled): 122.7 tok/s (quick control: 120.8)
- **Current best:**
  - Prose T=1.0 (sampled): **117.1 tok/s** (+5.5% vs control 111.0)
  - Code T=1.0 (sampled): **142.1 tok/s** (+17.6% vs control 120.8)
  - Prose T=0 / Code T=0: **123.9 / 167.9 tok/s** (unchanged so far)
- **Kept changes:**
  1. **Patch 0011 (`0011-accept-soft-gate.patch`):** Backported upstream Hibana `fa32d14c` (top-K and margin gate on sampled soft acceptance). Set `HIBANA_ACCEPT_SOFT=1.5` with `HIBANA_ACCEPT_SOFT_GATE=3:2.0` in `TUNING=v1.1`. Tokens outside the target's top-3 or more than 2.0 nats below the top token take the exact test, preventing tail/repetition amplification while speeding up sampled prose (+5.5%) and code (+17.6%).
- **Next up:**
  1. **Idea 2:** CUDA-graph independent branch overlap in `hibana/model/flashnext/moe.py` (run `shared_gate_up` + `shared_down` on a side CUDA stream concurrently with `route` + `w3_moe`). Lossless, bit-exact, speeds up both T=0 and T=1.0.
  2. **Idea 3:** Audit `hyper_combine` and `w3_linear` / `w3_moe` kernel bottlenecks and Triton 3.8.0 (`84051b6c`, `ff2bc741`).

## Trial Log

| Time (ET) | Idea | Quick Speed Check | Kept? | Notes |
|---|---|---|---|---|
| 2026-11-30 10:50 AM | Setup | N/A | N/A | Created branch `goal/speed-20261130` and quick speed check harness. |
| 2026-11-30 10:58 AM | Idea 1: Gated sampled soft acceptance (patch 0011, upstream `fa32d14c`) | Control (`0.35`, no gate): prose T1 111.0, code T1 120.8, prose T0 123.9, code T0 167.9. `s=0.75, 3:2.0`: 105.4 / 113.6. `s=1.0, 3:2.0`: 117.8 / 126.6. `s=1.5, 3:2.0`: 117.1 / 142.1. `s=1.0, 2:1.5`: 116.2 / 115.5. | **KEEP** (`s=1.5, gate 3:2.0`) | +5.5% sampled prose, +17.6% sampled code (tight runs 142.4, 141.5, 142.1). Exact test outside top-3 within 2.0 nats. |
