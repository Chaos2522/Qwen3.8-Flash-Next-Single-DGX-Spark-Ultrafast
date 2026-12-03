# v1.5.0 issue replies and release notes

These drafts describe the v1.5.0 candidate. Replies marked **Spark evidence pending** should wait for the
relevant measurements before closure.

## #24 · Long-list and essay repetition

**Spark evidence pending.**

v1.5.0's guard preserves distinct list lines that share a prefix, gives thinking more time before the long
low-novelty check, and can label visible repetition stops when enabled. These changes address the guard-related failure modes
we could replay. Some sustained lists and essays also failed with exact acceptance and the guard disabled.
The fast and exact list-and-essay comparison is ready, and those results are still needed to resolve the broader
report. [Retest command](../bench/v15-fix-retests/README.md)

## #25 · Tool-eval and Slovak throughput

The warm five-scenario bisect saw TC-87 score `[2, 0, 2]` on v1.0.0 itself. With TC-87 alone,
temperature 0 and seed 42, both v1.0.0 (`c4700cd930d6`) and v1.1.1 (`aa7a0be8f687`) passed 10/10.
The flip depends on warm server state. The earlier entry-removal experiment changed the result in one
warmed setup, and the baseline failure rules out patch 0004 as a prerequisite. We kept the tuned trunk
split-K entry and retired the optional toggle. The broader throughput score gap and reported Slovak
slowdown remain unresolved. [TC-87 retest results](../bench/v15-fix-retests/TC87-CHANGES.md)

## #30 · Quotes or backticks hold thinking open

Fixed in v1.5.0 with tedinoue's patch. A newline resets quote and backtick state, speculative verification
allows a legal close after a newline, and the lookup tables cover the target vocabulary. All four supplied
unit tests passed on CPU. [Patch](../patches/0029-think-close-line-state.patch)

## #31 · NaNs when sparse attention batches mix prompt lengths

Fixed by patch 0028, which masks unreadable partial outputs from empty sparse attention splits before the weighted
merge. This keeps a stale NaN out of the result for short rows. During diagnosis, 7 of 10 v1.4.0 boots showed the
symptom and 0 of 10 candidate boots did. [Patch](../patches/0028-qsa-empty-split-merge.patch)

## #33 · Higher effort can lower quality

**Spark evidence pending.**

v1.5.0 scales thinking repetition thresholds with the requested output limit and protects contiguous restatements
of the prompt. CPU replays show more room for long reasoning while sustained loops still close. The earlier
candidate did not reproduce the agent-task inversion, but guard stops coincided with the xhigh drop on the
long-context security cases. Paired effort runs are still needed to measure the quality effect; exact can
also exhaust its output budget with the guard disabled. [Retest command](../bench/v15-fix-retests/README.md)

## #34 · Shared-prefix copies stop early

**Spark evidence pending.** Synthetic token replays preserve the full shared-prefix list, and identical
lines still trigger a visible guard stop. The candidate includes a CPU replay of the 50-URL example from
the diagnosis and its identical-line control. The Qwen tokenizer replays are pending because the Cloud
proxy denied the Hugging Face download. When the guard ends visible output, set
`HIBANA_REPORT_REPETITION_STOP=1` to get `repetition` in Chat Completions or Messages. The default is `stop`.
[Tokenizer replay](../bench/v15-fix-retests/README.md#cpu-tokenizer-replays-for-34-and-43)

## #35 · Ignored thinking budget

Chat Completions and Messages honor explicit reasoning budgets and clamp them to the effective total
output cap. HTTP tests with a stub engine cover field precedence, invalid placement and values, and
effort mapping to the template. Effort sets instructions. The explicit reasoning budget and total cap
set token limits. The existing CPU engine tests exercise the actual close token. **Spark evidence
pending** for a live rerun of the reported generation. [Budget and effort table](../README.md#thinking-budgets-and-effort)

## #36 · Secret copied into streamed reasoning

The test value appeared in reasoning in 1 of 10 fast runs and 0 of 5 exact runs. It never appeared in the
visible answer in those trials. The samples are too small to distinguish the profiles. Reasoning came
from model output. The server has no path that copies the prompt directly into the reasoning response.

`HIBANA_OMIT_REASONING=1` now omits reasoning text from Chat Completions and Messages, including streams.
CPU HTTP tests verify the default and opt-in output. The model still sees the prompt and can quote it
in its answer or tool arguments. Reasoning is not a safe place for secrets. **Spark evidence pending**
for a deployment smoke test with the setting enabled.
[Diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/36#issuecomment-7362403208)

## #37 · Coding agent leaves required files missing

**Spark evidence pending.**

v1.5.0's explicit thinking budget can preserve output space on the Go implementation turn. The optional
named-tool budget also sets a deployment default for deliberate write turns. The failed Go turn used all
8,192 tokens and emitted no write. The Python run's missing files came from planning and still need a
client-side change. A Go workspace rerun is needed before closing. [Design and candidate](../patches/variants/README.md#37-go-writes-and-per-turn-output-limits)

## #38 · Visible decode slows during concurrent long prefills

In v1.4.0 and the v1.5.0 candidate, other clients’ 230K-token prompts can delay an active stream.
The scheduler can run two prefill steps before decode, with up to 4,096 prompt tokens per step.
The diagnosis reproduced the slowdown with thinking on and off.

`SMOOTH_STREAMING=1` can yield after one step when an active decode overlaps a single prefill. It defaults
to off. The one-prefill, one-stream test measured shorter pauses. Speed and throughput gains for the
reported three-client lane still need Spark evidence.
[Several clients at once](../README.md#several-clients-at-once)

## #39 · Long-context score gap with exact acceptance

The original v1.4.0 result was 26/45 for `TUNING=v1.1-exact` and 33/45 for default fast, one run
each. The ranking reversed on the v1.5.0 candidate. Across three temperature-zero runs per setup, fast
with exact acceptance averaged 35.7/45, default fast 28.3/45, and `PROFILE=exact` 37.3/45.

The seven-point gap on the candidate was concentrated in the structured-attack-data-32k case. This
documents a quality trade-off for the tested setups. The effect of sampled versus greedy acceptance
and the build and harness differences remain unresolved.
[Diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/39#issuecomment-7363861525)

## #40 · Borderline tool-eval warnings and MoE pair precision

**Spark evidence pending.**

The v1.5.0 candidate restores the model-layer cutoff to 1024 while keeping the W3 wide-kernel threshold at 256.
Set `HIBANA_MOE_PAIR_BF16_ROWS=256` to reproduce patch 0023's pair precision and overlap behavior. The earlier
0023 control reproduced the pre-0023 warning set with the model cutoff at 1024. Shipping that default depends on
the paired Spark suites and the uncached 561-token TTFT comparison.
[Patch](../patches/0032-moe-pair-rounding.patch) · [Retest](../bench/v15-fix-retests/README.md)

## #42 · Exact-profile rerun of Damian’s suite

The public exact-profile results are now in the recipe. The table covers the original fast and TensorFold
runs and the v1.5.0 exact rerun, with the differences in workload and harness called out. The reconstructed
short, coding, and lane workloads limit cross-engine comparisons. The published measurements leave the
exact profile’s three-client decode spread unverified.
[Exact-profile results](exact-profile-results.md)

## #43 · Reasoning closes while restating the input

**Spark evidence pending.** The last Spark candidate still forced a thinking close on `long_n24_k6` in
3 of 3 trials on the shell-quoting prompt, at 1,643–2,310 output tokens. It then streamed reasoning as
visible content until the 4,096-token cap. The candidate now discounts long n-grams copied from the prompt
when they recur in separated passages. Contiguous loops that extend beyond the source still qualify,
and each detector keeps its environment switch.

Synthetic replays pass. The tokenizer tests cover the shell prompt and reconstruct tedinoue’s 60-step
modular chain from the posted multiplier schedule. The pinned tokenizer was unavailable to the Cloud
runner. Live retests need to check the shell prompt, the original chain, and ordinary prose. A loop
that reuses input spans with different intervening words may now take longer to detect.
[Guard settings](../README.md#thinking-budgets-and-effort)

## v1.5.0 release notes · Draft

- Preserve legal thinking closes across lines containing stray quotes and backticks, including speculative
  drafts, and cover the full target vocabulary in the think-close tables. (#30)
- Protect shared-prefix copies and discount long thinking n-grams copied from the input. Keep the
  thinking thresholds scaled to the total output cap and the per-detector switches. Visible guard stops
  default to `stop`. Set `HIBANA_REPORT_REPETITION_STOP=1` to report `repetition`. CPU synthetic replays
  pass. The Qwen tokenizer replays and Spark generation checks are pending. (#24, #33, #34, #43)
- Honor explicit reasoning budgets on Chat Completions and Messages, clamped to the total output limit.
  CPU HTTP and close-token tests passed. The reported live generation still needs a Spark rerun. (#35)
- Add opt-in `HIBANA_OMIT_REASONING=1` for the two structured APIs, with CPU coverage for streamed and
  buffered responses. A Spark deployment smoke test is pending. (#36)
- Mask empty sparse-attention partial outputs so a stale NaN cannot reach short rows. (#31)
- Restore the Flash-Next model cutoff to 1024 with W3 kernel dispatch at 256. A runtime setting restores
  the 256-row model cutoff. The paired Spark tool-eval and TTFT comparison is pending. (#40)
- Keep the tuned trunk split-K entry. The warm bisect can fail on v1.0.0, and both historical tags passed
  10/10 isolated TC-87 trials. The broader throughput score and Slovak speed reports remain open. (#25)
- Explain concurrent prefill stalls and the default-off `SMOOTH_STREAMING` switch. Its speed effect in the
  reported three-client lane remains untested. (#38)
- Document the exact-profile rerun and the candidate’s measured fast-mode acceptance trade-off. (#39, #42)
- Keep the optional named-tool reasoning budget. Go write recovery still needs the original workspace
  and a Spark run. (#37)
