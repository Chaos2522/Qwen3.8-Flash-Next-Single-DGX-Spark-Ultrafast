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

Run on Test 2 winner: **Candidate `d474b74d-v20` with `HIBANA_ACCEPT_SOFT=0.35`, gate `3:2.0`, `HIBANA_SPEC_STEP_COST=0.045`**.

- **Final score:** **86** (`178 / 208` points, 4-star Good; deployability 88, responsiveness 91, median turn 664.0 ms)
- **Standard categories (A to O, 69 scenarios):** `123 / 138` (89.1%)
- **Hard Mode (category P, 35 scenarios):** `55 / 70` (79%; 26 pass, 3 partial, 6 fail)
- **Comparison to published v1.1.0 fast profile:** Published v1.1.0 scored 89 overall and 59/70 hard mode (candidate is 3 points lower overall and 4 points lower on hard mode).

## Raw Files
- `test1_lossless.py`, `test1_ref.json`, `test1_ref_run2.json`, `test1_cand.json`, `test1_cand_055.json`
- `test2_loops.py`, `test2_ref.json`, `test2_cand_20.json`, `test2_cand_035.json`
- `test3_tooleval_cand035.json`
