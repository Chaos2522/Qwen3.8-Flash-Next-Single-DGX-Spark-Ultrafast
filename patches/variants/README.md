# Optional v1.5 decision builds

Build each candidate with its own image name. The normal recipe applies none of these patches. The flags below
select only the variant named in the command.

| Issue | Build command from the recipe root | Runtime selection |
| --- | --- | --- |
| #40 | `HIBANA_IMAGE=hibana-flashnext-vision:v15-moe1024 V15_MOE_PAIR_VARIANT=1 docker compose build hibana` | Run that image with `HIBANA_MOE_PAIR_BF16_ROWS=1024` |
| #25 | `HIBANA_IMAGE=hibana-flashnext-vision:v15-w3-split V15_W3_SPLIT_VARIANT=1 docker compose build hibana` | Run that image with `HIBANA_W3_FLASHNEXT_TRUNK_SPLIT=0` |
| #37 | `HIBANA_IMAGE=hibana-flashnext-vision:v15-tool-budget V15_FORCED_TOOL_BUDGET_VARIANT=1 docker compose build hibana` | Run that image with `HIBANA_FORCED_TOOL_THINKING_BUDGET=512` and select a named write tool on the implementation turn |

In each command, Compose reads the runtime settings from the shell or `.env`. Keep using the selected
`HIBANA_IMAGE` when launching the service with the runtime setting. Every variant includes a build-time CPU check.

## #40 pair precision and dispatch

This ports the [Hibana draft](https://github.com/prestonlogan/hibana/pull/7). The 1024 override is used at both
Flash-Next MoE call sites for shared-expert overlap and BF16 pair output. The W3 kernel still dispatches its
wide schedule at 256 rows. The variant image behaves like the existing image unless the threshold is overridden.

## #25 tuned trunk split entry

The setting skips the explicit four-way split entry for shape `(13312, 2560, 16)`, including the same
row bucket used by smaller decode calls. The pre-existing geometry heuristic then selects two splits on
that shape. The option follows the diagnosis's entry-removal control. Other table entries and explicit split
arguments are unchanged. [TC-87 evidence](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/25#issuecomment-7367095537)

## #37 Go writes and per-turn output limits

The Go agent spent all 8,192 output tokens reasoning on a turn that needed to write `queue.go`. The log shows
`finish_reason: length` and zero tool calls. The Python agent run had a separate planning failure and never
issued the missing writes. [Diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/37#issuecomment-7362432209)

- Raising `max_tokens` gives each turn more room and increases worst-case latency. A model can still spend all
  of the added budget on reasoning.
- Explicitly setting `thinking_budget` on the write turn uses the v1.5 request field and lets the client choose
  the amount. A client can also replay a length-truncated turn once with thinking disabled, after checking that no
  write tool was emitted. Neither approach makes an unplanned write happen.
- The candidate applies a finite reasoning budget to turns where the client already selects a named tool. The
  write then has most of the same 8,192-token limit available. Planning and automatic tool selection keep their
  request or profile settings. An explicit per-request thinking budget still wins. Use 512 as the first retest
  setting and verify the file and tests in the caller's workspace.

For a Chat Completions write turn, send a registered `write_file` function in `tools` and
`"tool_choice":{"type":"function","function":{"name":"write_file"}}` with your existing `max_tokens`.
Messages uses `"tool_choice":{"type":"tool","name":"write_file"}`. The server already constrains the selected
tool's output. The agent still supplies the destination and file body, and the client still executes the call.
Use the original Go workspace and implementation turn to validate the candidate on Spark.
