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

**Spark evidence pending.**

The candidate includes an optional switch for the tuned Flash-Next trunk split-K entry added in v1.1.
The entry-removal control cleared the warm TC-87 failure during diagnosis. The #25 resolution waits on the
separate historical throughput bisect, and the reported Slovak slowdown remains open. [Switch and evidence](../patches/variants/README.md#25-tuned-trunk-split-entry)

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

**Spark evidence pending.**

Fixed in the v1.5.0 guard replay. The short repetition detector checks the full copied span against the prompt
and distinguishes lines whose contents differ. A repeated identical line still trips the guard. When the guard
ends the visible answer, Chat Completions reports `finish_reason: "stop"` by default. Set
`HIBANA_REPORT_REPETITION_STOP=1` to receive `finish_reason: "repetition"`.
[Guard settings](../README.md#what-this-repo-adds-to-dedenes-recipe)

## #35 · Ignored thinking budget

Fixed in v1.5.0. Chat Completions and Messages accept a nonnegative reasoning-token cap and force a thinking
close at that cap when thinking is open. `max_tokens` remains the total generation limit. Effort affects the
template's instructions. The README lists supported request fields and precedence. [API settings](../README.md)

## #36 · Secret copied into streamed reasoning

**Spark evidence pending.**

The v1.5.0 diagnosis saw the test value in reasoning on one fast run and saw no visible-answer disclosure.
The sample was too small to establish a profile difference. No server path that copies prompt text into
reasoning was found. This candidate has no verified fix for model-generated disclosure in reasoning.
[Diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/36#issuecomment-7362403208)

## #37 · Coding agent leaves required files missing

**Spark evidence pending.**

v1.5.0's explicit thinking budget can preserve output space on the Go implementation turn. The optional
named-tool budget also sets a deployment default for deliberate write turns. The failed Go turn used all
8,192 tokens and emitted no write. The Python run's missing files came from planning and still need a
client-side change. A Go workspace rerun is needed before closing. [Design and candidate](../patches/variants/README.md#37-go-writes-and-per-turn-output-limits)

## #38 · Visible decode slows during concurrent long prefills

**Spark evidence pending.**

The v1.5.0 investigation traced the pauses to other clients' long prefills. The behavior also occurs in v1.4.0,
with thinking on and off. v1.5.0 offers `SMOOTH_STREAMING=1` for the measured one-prefill, one-decode mix.
That option does not establish a fix for the reported three-client workload. [Diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/38#issuecomment-7370703265)

## #39 · Long-context score gap with exact acceptance

v1.5.0 documents the acceptance trade-off. Default fast mode uses relaxed acceptance and scored about seven
points lower than exact acceptance on the hard long-context pentest suite with the same 3-bit experts.
`PROFILE=exact` uses exact acceptance and NVFP4 experts for full accuracy. This is a README clarification.
[Diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/39#issuecomment-7363861525)

## #40 · Borderline tool-eval warnings and MoE pair precision

**Spark evidence pending.**

The v1.5.0 candidate restores the model-layer cutoff to 1024 while keeping the W3 wide-kernel threshold at 256.
Set `HIBANA_MOE_PAIR_BF16_ROWS=256` to reproduce patch 0023's pair precision and overlap behavior. The earlier
0023 control reproduced the pre-0023 warning set with the model cutoff at 1024. Shipping that default depends on
the paired Spark suites and the uncached 561-token TTFT comparison.
[Patch](../patches/0032-moe-pair-rounding.patch) · [Retest](../bench/v15-fix-retests/README.md)

## #43 · Reasoning closes while restating the input

**Spark evidence pending.**

Fixed in the v1.5.0 guard replays. The long low-novelty check has a configurable minimum of 512 tokens before
length scaling and allows contiguous repeated spans that match the input. Each detector has its own off switch.
The replay still catches sustained repetition once it exceeds the copied source.
[Guard settings](../README.md#what-this-repo-adds-to-dedenes-recipe)

## v1.5.0 release notes · Bug fixes

- Preserve legal thinking closes across lines containing stray quotes and backticks, including speculative
  drafts. Cover the full target vocabulary in the think-close tables. (#30)
- Prevent shared-prefix list truncation and early closes during copied reasoning. Scale thinking repetition
  thresholds for longer output caps and provide per-detector switches. Visible guard stops default to `stop`.
  Set `HIBANA_REPORT_REPETITION_STOP=1` to report `repetition`. (#24, #33, #34, #43)
- Honor explicit reasoning budgets in Chat Completions and Messages, within the existing total output cap. (#35)
- Mask empty sparse-attention partial outputs so a stale NaN cannot reach short rows. (#31)
- Restore the Flash-Next model cutoff to 1024 with W3 kernel dispatch at 256, pending the paired Spark comparison.
  A runtime setting restores the 256-row model cutoff. (#40)
- Document the relaxed-acceptance trade-off on hard long-context work and the exact profile for full accuracy. (#39)
- Provide optional builds for the W3 trunk split entry and forced-tool reasoning budgets. The #25 decision awaits
  its separate bisect. Go write recovery still needs a Spark run. (#25, #37)
- Prepare one unattended Spark run with paired tool-eval and TTFT checks, long-output retests, agent-effort retests,
  and JSON receipts. The run is pending. (#24, #33, #40)
- The diagnosis documented remaining reasoning disclosure and concurrent prefill stalls. These reports have no
  verified release fix. (#36, #38)
