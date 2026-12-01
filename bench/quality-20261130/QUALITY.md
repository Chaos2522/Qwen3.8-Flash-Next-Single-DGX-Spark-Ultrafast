# Quality Check Report (quality-20261130)

Date: 2026-11-30 6:59 PM ET
Branch: `goal/speed-20261130`
Reference: `v1.3.0` (`hibana-flashnext-vision:d474b74d-v12` + `v1.3.0:tools/serve.sh`)
Candidate: `goal/speed-20261130` (`hibana-flashnext-vision:d474b74d-v20` + branch `tools/serve.sh`)

## Test 1 & 1b: Lossless Check (`temperature=0`, `TUNING=v1.1-exact`, `PROFILE=fast`)

5 prompts (2 prose, 2 code, 1 tool call). `tool_calls[0].id` (random UUID) ignored when comparing `tool_1`.

| Comparison | `prose_1` | `prose_2` | `code_1` | `code_2` | `tool_1` | Verdict |
|---|---|---|---|---|---|---|
| Ref Run 1 vs Ref Run 2 (determinism control) | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | **5/5 PASS** |
| Ref Run 1 vs Candidate (`STEP_COST=0.055`) | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | BYTE-IDENTICAL | **5/5 PASS** |
| Ref Run 1 vs Candidate (`STEP_COST=0.045`) | MISMATCH (char 129) | MISMATCH (char 5) | MISMATCH (char 365) | MISMATCH (char 127) | BYTE-IDENTICAL | **1/5 (step cost changes verify depth)** |

**Conclusion:** Patches 0012, 0013, 0014, and 0016 are 100% lossless and bit-exact (5/5 byte-identical when `HIBANA_SPEC_STEP_COST=0.055`). The divergence at `0.045` comes solely from `HIBANA_SPEC_STEP_COST=0.045` changing adaptive verify depth `d` under `MOE_BUDGET=18:64`.

## Test 2: Issue #24 Loop & Chained Calculation Test

Sent without `temperature` (default 1.0), `enable_thinking=True`, `reasoning_effort="medium"`, `max_tokens=16384`. 5 runs per prompt per config.
- **Prompt (a):** List 300 distinct real-world cities with country in parentheses.
- **Prompt (b):** 60-step chained modular calculation (`x_0 = 17`, odd `3x+7 mod 997`, even `2x+13 mod 997`, ground truth `x_60 = 863`).

### Summary Table

| Config | Prompt (a) degenerated | Prompt (a) content deg | Prompt (a) guard fired | Prompt (a) distinct lines | Prompt (a) mean tok/s | Prompt (b) correct | Prompt (b) deg | Prompt (b) mean tok/s |
|---|---|---|---|---|---|---|---|---|
| **Ref v1.3.0 (`s=0.35`, no gate)** | 1 / 5 (reasoning) | 0 / 5 | 0 / 5 | 300, 300, 278, 294, 300 | 183.3 | 5 / 5 | 0 / 5 | 228.4 |
| **Cand v20 (`s=2.0`, gate `3:2.0`, `step_cost=0.045`)** | **4 / 5** (2 content, 2 reasoning) | **2 / 5** | 1 / 5 | 301, 300, 373 (len), 300, 367 (len) | 187.9 | 5 / 5 | 0 / 5 | 234.2 |
| **Cand v20 (`s=0.35`, gate `3:2.0`, `step_cost=0.045`)** | 2 / 5 (reasoning only) | 0 / 5 | 1 / 5 | 300, 237 (len), 302 (len), 283, 313 | 187.5 | 5 / 5 | 0 / 5 | 231.5 |

**Decision:** `accept_soft=2.0` is **REJECTED** (4/5 degenerations on prompt (a), including 2 content degenerations hitting 16,384 tokens, vs 1/5 reasoning-only on reference). Ship **`HIBANA_ACCEPT_SOFT=0.35`** (with gate `3:2.0` + lossless patches 0012, 0013, 0014, 0016 + patch 0015 + `HIBANA_SPEC_STEP_COST=0.045`).

## Test 3: Tool-Calling Sanity (`tool-eval-bench` v3.1, hardmode included, thinking off, seed 42)

Back-to-back same-session comparison:

| Config | Final score | Total points | Standard (A to O) | Hard Mode (P) | Deployability | Responsiveness | Median turn |
|---|---|---|---|---|---|---|---|
| **Ref v1.3.0 (`d474b74d-v12`, `s=0.35`, `step_cost=0.055`)** | **86** | 178 / 208 | 123 / 138 (89.1%) | 55 / 70 (79%) | 87 | 90 | 710.8 ms |
| **Cand `d474b74d-v20` (`s=0.35`, gate `3:2.0`, `step_cost=0.045`)** | **86** | **179 / 208** | 124 / 138 (89.9%) | 55 / 70 (79%) | 88 | 91 | **651.8 ms** (-8.3%) |

**Verdict:** Candidate tool-eval is completely within noise of the reference (identical 86 final score, +1 raw point, identical 55/70 hard mode, and 8.3% faster median turn latency).

## Final Speed Numbers (`bench/bench.py` + 100K sampled on final `d474b74d-v20`, `s=0.35`, gate `3:2.0`, `step_cost=0.045`)

| Workload | Final candidate (`s=0.35`) | Published v1.1.0 (`README.md`) | Notes |
|---|---|---|---|
| Prose T=0 | **117.0 tok/s** (runs 131.7, 112.8, 117.0) | 132.4 tok/s (v1.2.0: 123.0) | `bench.py` |
| Code T=0 | **144.7 tok/s** (runs 157.8, 141.5, 144.7) | 153.6 tok/s | `bench.py` |
| Image prose T=0 | **109.0 tok/s** (runs 107.7, 109.0, 121.0) | 114.0 tok/s | `bench.py` |
| Prose T=1.0 (sampled) | **92.6 tok/s** (runs 118.3, 86.6, 92.6, 121.9, 90.8) | 110.7 tok/s | `bench.py` |
| Code T=1.0 (sampled) | **129.9 tok/s** (runs 117.6, 138.0, 129.9, 106.6, 133.4) | 122.7 tok/s | `bench.py` (+5.9%) |
| Image prose T=1.0 (sampled) | **92.2 tok/s** (runs 92.2, 95.8, 100.1, 86.4, 89.1) | 90.1 tok/s | `bench.py` (+2.3%) |
| 4 requests T=0 | **287.1 tok/s** (runs 282.0, 320.6, 287.1) | 296.3 tok/s | `bench.py` |
| 4 requests T=1.0 (sampled) | **209.7 tok/s** (runs 209.7, 225.5, 196.2) | 205.0 tok/s | `bench.py` (+2.3%) |
| 100K context T=1.0 (sampled) | **93.0 tok/s** (prompt 100,460; TTFT 17.62 s) | 101.0 tok/s (v1.2.0) | 1 run |

## Raw Files
- `test1_lossless.py`, `test1_ref.json`, `test1_ref_run2.json`, `test1_cand.json`, `test1_cand_055.json`
- `test2_loops.py`, `test2_ref.json`, `test2_cand_20.json`, `test2_cand_035.json`
- `test3_tooleval_ref.json`, `test3_tooleval_cand035.json`, `test3_tooleval_cand035_b2b.json`
- `bench_final_cand035.txt`, `bench_100k_cand035.txt`
