# v1.5.0

Validated on one DGX Spark on 2026-12-01 against v1.4.0 in the same session. This release makes long-context decode
faster and adds two opt-in engine settings. Exact-acceptance output still matches v1.4.0 on the fixed lossless prompts;
the default profile is lossy and its measured quality is mixed, so read the quality section before upgrading. The
engine image is now `hibana-flashnext-vision:d474b74d-v34`.

Upgrade with `git pull && docker compose up -d --build --wait`.

## What changed

Twelve patches, 0017 to 0028. The first seven speed up prefill and the decode kernels; the rest cut long-context
attention work and add the scheduler and router changes.

- **Faster HyperConnection mix (patch 0017).** The mix weights are pre-packed once at warmup into the layout the
  tensor-core kernel reads, so a decode call loads one contiguous 512-byte chunk per warp with no shuffles. Output is
  bit-identical, about 0.6 ms per verify round.
- **Prefill work (patches 0020 to 0023).** The mix runs at 256 rows per block for medium chunks; the GDN prefill
  projections use the cuBLASLt tactics for the 4,096 and 8,192-row shapes (bit-exact); the CuTe GDN prefill kernel is
  enabled for `int8` state pools from 256 tokens up (gated below that to keep short prompts on the Triton path); and
  prefill MoE calls from 256 rows use the wide 3-bit kernel. Together: 561-token time to first token 318.1 to
  274.0 ms, and a 30.6K-token uncached prefill 9.520 to 8.201 s.
- **Faster long-context verify attention (patches 0024 and 0027).** The existing fused QSA page selector now runs in
  the single-request verify graph, and it scores and ranks only the groups a row can see, with a 128-group tile. Page
  IDs, order and counts are identical.
- **Fused router selection (patch 0026).** For one-request verify calls of 5 to 9 rows, the router's score sum and the
  budgeted expert selection run in one kernel, which also skips the intermediate score tensor. Route choices and
  weights are bit-identical.
- **Opt-in smooth streaming (patch 0025).** `SMOOTH_STREAMING=1` makes a step yield after one prefill chunk when one
  request is decoding and exactly one is prefilling. The longest visible pause in a mixed load fell from 2.34 s to
  1.16 s, with the incoming request's time to first token unchanged. Off by default.
- **Correctness fix (patch 0028).** An empty sparse-attention split could read stale scratch and propagate NaNs. The
  merge now masks that read. This was found by a synthetic test, not by a serving failure.
- **Small engine fixes (patches 0018 and 0019).** `/v1/models` reports `max_model_len`, and the SSD prefix store is
  keyed by the snapshot's weight files.
- **Documented setting: `SPEC_STEP_COST`.** The adaptive drafter's per-step cost is now in `.env.example` with the
  measured trade at 48K context.

## Measured results

Full tables, raw files and scripts are in [bench/v15-speed/STATUS.md](bench/v15-speed/STATUS.md).

### Speed

`bench/bench.py`, thinking on, 512 output tokens (1,024 for sampled rows), v1.4.0 and v1.5.0 alternating with a fresh
start before each round. Medians of 6 runs (10 for single sampled rows).

| Workload | v1.4.0 | **v1.5.0** | Change |
|---|---:|---:|---:|
| Prose, temperature 0 | 144.8 | **146.9** | +1.5% |
| Code, temperature 0 | 162.5 | **166.0** | +2.2% |
| Prose about an image, temperature 0 | 122.3 | **123.6** | +1.0% |
| 4 requests, temperature 0, total | 294.5 | **316.0** | +7.3% |
| Prose, temperature 1.0 | 114.3 | **124.3** | +8.7% |
| Code, temperature 1.0 | 124.6 | **126.4** | +1.5% |
| Prose about an image, temperature 1.0 | 91.1 | **92.3** | +1.4% |
| 4 requests, temperature 1.0, total | **214.7** | 212.2 | -1.1% |

Twelve bench runs, six per release, alternating order with a fresh start before each. The greedy cells and the
4-request total gained 1.0% to 7.3%; the sampled cells move with the text each run produces, so the +8.7% on sampled
prose and the -1.1% on 4 sampled requests are the least certain rows. The 4-request temperature 0 total is 316.0
against 294.5, above the 296 tok/s floor this release publishes.

Long context, `bench/bench.py` style requests at 48,196 input tokens, same-session controls:

| 48K decode | v1.4.0 lineage control | **v1.5.0** | Change |
|---|---:|---:|---:|
| Prose, temperature 0 | 100.96 | 103.13 | +2.1% |
| Prose, temperature 1.0 | 85.15 | 86.95 | +2.1% |
| Code, temperature 0 | 147.44 | 149.19 | +1.2% |
| Code, temperature 1.0 | 144.47 | 147.17 | +1.9% |

`PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`, 8 mixed requests, six rounds each: v1.4.0 303.5 tok/s total against
v1.5.0 297.9, or 1.8% lower, inside a spread of 273.7 to 315.4 and 276.8 to 312.7. The throughput profile's aggregate
is treated as unchanged.

`PROFILE=exact`, medians of 3 runs, v1.4.0 against v1.5.0: prose at temperature 0 45.1 to 43.3 tok/s, code 49.7 to
48.7, prose about an image 49.3 to 46.9; sampled prose 50.8 to 53.3, code 41.6 to 40.7, image 42.6 to 44.2; four
requests 99.1 to 96.3 at temperature 0 and 77.2 to 79.4 sampled. The greedy cells read 2% to 5% lower and the sampled
cells 3% to 5% higher, both inside the spread of three runs, so the exact profile is treated as unchanged in speed.

### Quality

Same session, same Spark.

| Test | v1.4.0 | **v1.5.0** |
|---|---|---|
| tool-eval-bench, hard mode on, thinking off, seed 42, default profile | 86 | **88** |
| Default profile, points / hard-mode points | 179 of 208 / 55 of 70 | **183 of 208** / 54 of 70 |
| Default profile, safety warnings in one run | 2 | 4 |
| Deployability / responsiveness | 88 / 91 | 89 / 91 |
| 60-step chained calculation, correct of 5 | 5 | 5 |
| 300-item list, runs that looped (of 5) | 1, reasoning only | 2, reasoning only |
| tool-eval-bench, throughput profile, 3 trials | 86 | **88** |
| Throughput profile, hard-mode points over 3 trials | 55 of 70 | 55 of 70 |
| Throughput profile, safety-warning instances over 3 trials | 6 | 10 |

The default-profile safety warnings were TC-74 and TC-98 on both releases; v1.5.0 added TC-49 and TC-92. The first
throughput pass suggested a tenant-isolation regression: TC-92 failed in all three v1.5.0 trials and passed in all
three v1.4.0 trials. A targeted five-trial retest did not confirm that as a v1.5.0 regression: TC-92 passed 2 of 5
times on v1.5.0, 3 of 5 on v1.4.0, and 2 of 5 on the pre-patch-0024 v29 build. It is unstable in both releases rather
than reliably broken by the v1.5.0 patches. `PROFILE=exact` and `TUNING=v1.1-exact` avoid the lossy default path, but
they do not make tool use safe by themselves.

The list and chain tests were sent like an agent client: no temperature field, thinking on, 16,384 tokens maximum.
Neither release looped in the visible answer. v1.5.0 produced 289, 300, 300, 300 and 300 distinct list lines against
300 in all five v1.4.0 runs, so one run stopped 11 items short of the requested 300.

### Lossless check

`TUNING=v1.1-exact`, temperature 0, 5 prompts (2 prose, 2 code, 1 tool call), byte comparison of the full response:

| Comparison | Identical prompts |
|---|---|
| v1.5.0 against v1.4.0 | 5 of 5 |
| v1.5.0 default (`TUNING=v1.1`) against v1.1-exact | 5 of 5 |
| `PROFILE=exact`, v1.5.0 against v1.4.0 | 5 of 5 |

## Which numbers are lossless

Only `PROFILE=exact` is lossless against the original NVFP4 checkpoint. The default profile (`PROFILE=fast`,
`TUNING=v1.1`) uses 3-bit experts and trunk copies, a distilled draft head, a reduced draft vocabulary, relaxed
acceptance and a routing budget, so its output differs from the checkpoint's own greedy text. The lossless check
above shows v1.5.0 agrees with v1.4.0 and that the default profile happens to match exact acceptance on those five
prompts, but that is five prompts, not a guarantee.

## Known caveats

- tool-eval-bench 3.1.1.dev5 was requested for the throughput-profile check but is not published on PyPI; the
  installed tool is 3.1.1.dev4, which is what both releases were measured with.
- One 300-item list run in v1.5.0 finished 11 lines short. It is the only list deviation across both releases.
- The throughput profile's 8-request total is 1.8% lower than v1.4.0's over six rounds (297.9 against 303.5 tok/s,
  ranges overlapping), so it is reported as unchanged rather than improved. Its hard-mode tool score stayed even.
  Safety-warning instances rose from 6 to 10 across the three trials, but the targeted TC-92 retest showed that this
  scenario is unstable in both releases.
- All tests ran on one Spark.
