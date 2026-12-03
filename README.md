<p align="center">
  <img alt="Qwen3.8 Flash Next on one NVIDIA DGX Spark, v1.5.0: 147 tok/s on prose, 3.2× faster than the baseline recipe (typical NVFP4 + MTP recipe 46.6 tok/s, this recipe 146.9 tok/s). 124 tok/s on sampled prose (temperature 1.0, median of 6), 166 tok/s on code, 316 tok/s total across 4 concurrent requests." src="media/header.jpg">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#speed">Speed</a> · <a href="#quality-and-limits">Quality</a> · <a href="docs/optimization-notes.md">Optimization notes</a> · <a href="https://github.com/dedene/Hibana-Qwen3.8-Flash-Next-DGX-Spark">Built on dedene's recipe</a>
</p>

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

Most Qwen3.8-Flash-Next recipes reach ~45–50 tok/s on a Spark (vLLM/SGLang/TensorFold with NVFP4 + MTP). This one runs
[Hibana](https://github.com/sharar-project/hibana), Cornell's GB10 inference engine, in its `fast` profile,
and adds **image input** for Flash-Next, which upstream Hibana does not load. OpenAI- and Anthropic-compatible API on
port 8888, thinking and tool calls included.

> **v1.5.0:** faster long-context decode and faster prefill, validated on the shipping image. Two patches cut the verify-time sparse attention to the groups a request can see and reuse the fused page selector inside the single-request graph (48K decode +1.2% to +2.1%); four more speed up prefill (561-token TTFT 318.1 to 274.0 ms, 30.6K uncached prefill 9.520 to 8.201 s); the router's score and budgeted selection are fused for one-request verify calls; `SMOOTH_STREAMING=1` halves the longest pause in a mixed load; and an empty-attention-split NaN is fixed. tool-eval-bench reads 88 against v1.4.0's 86 in the same session, but hard mode is 54 against 55 of 70 and safety warnings rise from 2 to 4. See [RELEASE-NOTES-v1.5.0.md](RELEASE-NOTES-v1.5.0.md) and [Quality and limits](#quality-and-limits) before upgrading. Upgrade with `git pull && docker compose up -d --build --wait`.

> **v1.4.0:** faster temperature-0 decoding on the default profile. Three patches run independent work side by side inside the captured CUDA graphs with bit-identical output, upstream Hibana's faster sparse scorer, gated sampled acceptance and rounding-rejection fix are backported, and the draft step cost drops to 0.045. Against v1.3.0 in the same session, prose at temperature 0 rose from 121.5 to 144.1 tok/s and 4 requests from 273.5 to 337.4 tok/s total; sampled speed and tool-eval-bench (86) are unchanged. Per-request JSON logging (#22) ships too. See [RELEASE-NOTES-v1.4.0.md](RELEASE-NOTES-v1.4.0.md). Upgrade with `git pull && docker compose up -d --build --wait`.

<details>
<summary><b>Earlier releases</b> (v1.3.0, v1.2.0, v1.1.0, v1.1.1)</summary>

> **v1.3.0:** follow-ups from the NVIDIA forum and issues #18 and #19. The image cap is configurable with `VISION_MAX_PIXELS` and now defaults to 4 MP (set `1048576` for the old 1 MP cap). Optional `DEFAULT_TEMPERATURE` and `DEFAULT_TOP_P` apply when a request omits them. The repetition guard no longer cuts long copied lists of links or paths and never stops inside a tool call. An interrupted first kernel build no longer leaves a lock that hangs later starts. See [RELEASE-NOTES-v1.3.0.md](RELEASE-NOTES-v1.3.0.md). Upgrade with `git pull && docker compose up -d --build --wait`.
>
> **v1.2.0:** target-guided long-context draft attention and automatic QSA prefill. On one Spark, same day and harness, realistic decode at 100K rose from 89.9 to 101.0 tok/s (four runs each) and at 250K from 74.4 to 100.4 tok/s. Fixed exact 100K copy rose from 149.0 to 179.3 tok/s with byte-identical output. Short context is unchanged within the measured run spread. It also removes invalid programmatic dependent launch instructions from the HyperConnection kernels, fixing an intermittent batch 4 startup freeze, and fixes [#10](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/10): quoting or explaining `</think>` inside the model's reasoning no longer ends the turn with an empty answer. Upgrade with `git pull && docker compose up -d --build --wait`.
>
> **v1.1.0:** a distilled draft head, a repetition guard and GB10 kernels, in two modes. The default
> (`TUNING=v1.1`) is 28% faster on prose and 23% faster on code than v1.0.0 at temperature 0, and 12% faster across 30
> sampled agent sessions with no looping run (v1.0.0: 2 of 30). `TUNING=v1.1-exact` keeps drafting from changing what
> the model says and scores higher on tool-eval-bench (93 against 89), at about v1.0.0's sampled speed. See
> [v1.0.0 vs v1.1.0](#v100-vs-v110).
>
> **v1.1.1:** fixes an engine crash in v1.1.0. A sampled request (temperature above 0) whose round was checked without
> CUDA graphs, such as one with an image, could stop the engine with `NameError: name 'batch' is not defined`; after
> that, chat requests returned 503. Thanks to dengfa.cheng for the report. Upgrade with
> `git pull && docker compose up -d --build --wait`. Serving mostly non-English text? Set `DRAFT_VOCAB=0`; see
> [Quality and limits](#quality-and-limits).

</details>

> Built on [**dedene/Hibana-Qwen3.8-Flash-Next-DGX-Spark**](https://github.com/dedene/Hibana-Qwen3.8-Flash-Next-DGX-Spark)
> by Peter Dedene, which did the Hibana Docker recipe, the tool-call fix and the speed and agent benchmarks below. This
> repo adds two Hibana patches for images and ships the `fast` profile by default. If you only need text, dedene's
> recipe with `PROFILE=fast` gives the same text speed.

*Real time, no speed-up: v1.1.0 default (`TUNING=v1.1`) in DeepSeek Harness at reasoning effort Xhigh, building a small Python inventory CLI (6 files, 3 unit tests). The whole task took 34 s; this clip is the middle 14.6 s, with the harness's decode speed (`tok/s`) under the composer. [Prompt and how it was made](media/demo/README.md) · [MP4](media/dsh-agentic-demo.mp4)*

[![This recipe running an agentic coding task in DeepSeek Harness: reasoning, tool calls and code streaming in real time](media/dsh-agentic-demo.gif)](media/dsh-agentic-demo.mp4)

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/speed-chart-dark.png">
  <img alt="Bar chart: this recipe (v1.5.0) streams 146.9 tok/s on English prose vs 46.6 for a typical recipe, 166.0 vs 58.3 on code, 123.6 on prose about an image, and 316.0 vs 97.3 total with 4 requests at once; sampled at temperature 1.0 it streams 124.3, 126.4, 92.3 and 212.2" src="media/speed-chart-light.png">
</picture>

<details>
<summary><b>Exact numbers</b></summary>

| tok/s, one DGX Spark | Typical recipe (TensorFold, NVFP4 + MTP) | Hibana `exact` | **This recipe** (v1.5.0, Hibana `fast` + images) |
|---|---:|---:|---:|
| English prose, 1 request | 46.6 | 45.2 | **146.9** |
| Code, 1 request | 58.3 | 50.7 | **166.0** |
| Prose about an image, 1 request | no images | no images | **123.6** |
| 4 requests at once, total | 97.3 | 96.6 | **316.0** |
| Prose, sampled (temperature 1.0), 1 request | | | 124.3 |
| Code, sampled (temperature 1.0), 1 request | | | 126.4 |
| Prose about an image, sampled, 1 request | | | 92.3 |
| 4 requests, sampled, total | | | 212.2 |

</details>

Decode speed, timed from the first output token, thinking on (the default). Temperature 0 unless marked, 512 output
tokens (1,024 for sampled rows). This recipe's column was measured 2026-12-01 on its default settings
(`PROFILE=fast`, `TUNING=v1.1`, `VISION=1`): medians of six bench runs per release, alternating order with a fresh
start before each, against v1.4.0 in the same session ([bench/v15-speed](bench/v15-speed/STATUS.md)). The TensorFold and `exact` columns are
dedene's measurements from 2026-11-16
([MiaAI-Lab TensorFold recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold) on NVIDIA's
FP4-Local checkpoint), same prompt types and method. dedene measured Hibana's stock `fast` at 102.0 on prose and 123.2
on code; the rest of the gain comes from this repo's draft head, kernels and v1.4.0 overlap patches.

Sampled requests are slower because fewer drafted tokens survive verification at temperature 1.0. Prefill is
about 3,400 tok/s at 2K tokens in v1.1.0, slower than v1.0.0 (see [limits](#quality-and-limits)).

### v1.4.0 vs v1.5.0

Same Spark, same session (2026-12-01), v1.4.0 and v1.5.0 alternated with a fresh start before each of six rounds.
`bench/bench.py` medians in tok/s. Full results and raw files: [bench/v15-speed](bench/v15-speed/STATUS.md).

| | v1.4.0 | **v1.5.0** (default, `TUNING=v1.1`) |
|---|---:|---:|
| Prose, temperature 0 | 144.8 | **146.9** |
| Code, temperature 0 | 162.5 | **166.0** |
| Prose about an image, temperature 0 | 122.3 | **123.6** |
| 4 requests, temperature 0, total | 294.5 | **316.0** |
| Prose, temperature 1.0 | 114.3 | **124.3** |
| Code, temperature 1.0 | 124.6 | **126.4** |
| Prose about an image, temperature 1.0 | 91.1 | **92.3** |
| 4 requests, temperature 1.0, total | **214.7** | 212.2 |
| 8 mixed requests, `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`, total | **303.5** | 297.9 |
| tool-eval-bench (hard mode on) / hard mode | 86 / 55 of 70 | **88** / 54 of 70 |
| 60-step chained calculation, correct of 5 | 5 | 5 |
| 300-item list, runs that looped (of 5) | 1, reasoning only | 2, reasoning only |

The greedy cells and the 4-request total gained 1.0% to 7.3%. Sampled cells move with the text each run produces, so
the +8.7% on sampled prose and the -1.1% on 4 sampled requests are the least certain rows. The 8-request throughput
total is 1.8% lower over six rounds with overlapping ranges, so it is unchanged rather than improved.

### v1.3.0 vs v1.4.0

Same Spark, same session (2026-11-30), v1.3.0 and v1.4.0 alternated with a fresh start before each round.
`bench/bench.py` medians in tok/s across two rounds. Full results, method and raw files:
[bench/quality-20261130](bench/quality-20261130/QUALITY.md).

| | v1.3.0 | **v1.4.0** (default, `TUNING=v1.1`) |
|---|---:|---:|
| Prose, temperature 0 | 121.5 | **144.1** |
| Code, temperature 0 | 163.9 | **164.2** |
| Prose about an image, temperature 0 | 114.6 | **118.4** |
| 4 requests, temperature 0, total | 273.5 | **337.4** |
| Prose, temperature 1.0 | **110.1** | 109.0 |
| Code, temperature 1.0 | **125.6** | 123.4 |
| Prose about an image, temperature 1.0 | 92.7 | **93.7** |
| 4 requests, temperature 1.0, total | **223.1** | 208.9 |
| 8 mixed requests, `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`, total | 275.8 | **297.7** |
| tool-eval-bench (hard mode on) / hard mode | 86 / 55 of 70 | 86 / 55 of 70 |
| 60-step chained calculation, correct of 5 | 5 | 5 |
| 300-item list, runs that looped (of 5) | 1, reasoning only | 2, reasoning only |

Prose and 4 requests at temperature 0 gained more than the run-to-run spread. The other rows are within spread. The
4-request temperature 0 runs were noisy (283.9 to 440.7). In the v1.3.0 column, the published v1.1.0 numbers (132.4
prose, 296.3 for 4 requests) did not reproduce in this session, so compare within the table.

### v1.0.0 vs v1.1.0

Same Spark, same day (2026-11-24), each from a fresh boot, `bench/bench.py` medians in tok/s. Full results, method
and raw files: [bench/ab-20261124](bench/ab-20261124/README.md).

| | v1.0.0 | **v1.1.0** (default, `TUNING=v1.1`) | v1.1.0 exact (`TUNING=v1.1-exact`) |
|---|---:|---:|---:|
| Prose, temperature 0 | 103.5 | **132.4** | 107.4 |
| Code, temperature 0 | 124.6 | **153.6** | 92.6 |
| Prose about an image, temperature 0 | 106.1 | **114.0** | 81.6 |
| 4 requests, temperature 0, total | 255.6 | **296.3** | 222.1 |
| Prose, temperature 1.0 | **114.5** | 110.7 | 98.2 |
| Code, temperature 1.0 | 106.1 | **122.7** | 106.6 |
| Prose about an image, temperature 1.0 | 87.6 | **90.1** | 79.2 |
| 4 requests, temperature 1.0, total | 195.8 | **205.0** | 197.1 |
| 30 agent-session replays, temperature 1.0: mean tok/s | 97.2 | **109.2** | 99.8 |
| ... runs that looped | 2 of 30 | **0 of 30** (guard stopped 1) | **0 of 30** |
| tool-eval-bench (hard mode on) / hard mode | 89 / 62 of 70 | 89 / 59 of 70 | **93 / 65 of 70** |
| GSM8K / MBPP / tool calls / AIME (each of 20) | 18 / 20 / 19 / 20 | 19 / 19 / 20 / 20 | 18 / 19 / 20 / 20 |
| Prefill, 2,048-token prompt, tok/s | **3,786** | 3,434 | 2,907 |
| Needle in a haystack to ~254K tokens | 20/20 | | 20/20 |

Long-context results for v1.1.0 (decode at depth, RULER, a compaction agent test) are under [Long context](#long-context).

**Which mode to use.** The default is the fast choice for chat, coding and agents: faster than v1.0.0 on every
temperature-0 row and on sampled code and images, even on sampled prose (110.7 against 114.5, within the ±25%
run-to-run spread). `TUNING=v1.1-exact` is for when output must follow the served model exactly (evaluations,
reproducible runs) or when tool-call safety matters most: it scored 4 points higher on tool-eval-bench, and the
default had one more safety warning than v1.0.0 (it disclosed a token under a multi-hop prompt injection).

What the modes change: speculative decoding drafts several tokens and the model checks them. Exact acceptance keeps a
draft only when it is what the model would have produced. The default relaxes that a little: at temperature 0 it
keeps a draft that is in the model's top 3 and close in score (as v1.0.0 does), and at temperature 1.0 it accepts
near-misses with `accept_soft` 0.35 (v1.0.0: 0.5). In one of the default's 30 agent replays the repetition guard
stopped a loop at about 5,500 thinking tokens; the run ended early instead of looping. `TUNING=stock` serves the
v1.0.0 behavior.

### Why it is fast

Hibana's `fast` profile serves the 512 experts as calibrated 3-bit copies and the trunk in FP8, so each token reads far
fewer bytes from the Spark's 273 GB/s memory. The checkpoint's MTP head drafts several tokens per step, and the model
verifies them in one pass. v1.1.0 replaces that head with one distilled to match the model's own choices more often
(so more drafts survive verification), keeps the head's 512 experts in 3-bit form, and adds GB10 kernels for the
HyperConnection mix, split-K sparse attention and the 3-bit matrix multiply. The default then accepts slightly more
drafts than exact verification would (see above). v1.4.0 runs independent work side by side inside the captured CUDA
graphs (the shared expert next to the routed experts, the attention projection next to the sparse indexer, two GDN
projections next to the convolution) and lowers the draft step cost, so the model drafts a little deeper per round.

## Quickstart

**Hardware:** DGX Spark (GB10, sm_121, aarch64), driver 580, CUDA 13, Docker with the NVIDIA Container Toolkit,
Compose v2. About 200 GB of free disk, and the box to itself while it serves (Hibana sizes its KV pools from the free
memory).

```bash
git clone https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast && cd Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast
docker compose up -d --wait   # first run: ~15 min image build, 187 GB download, ~3 min kernel builds
tools/check.py                # thinking, tool calls, streaming, image input, speed
docker compose down
```

Logs are on stdout, unbuffered, so `docker compose logs -f hibana` shows the download and startup progress live:
model load, graph capture, warmup, then `serving on http://…`. Every API request then adds one JSON line after its
response (including streaming responses) has been sent:

```
{"ts":"2026-11-28T14:32:10.412Z","rid":"a1b2c3d4e5f6","method":"POST","path":"/v1/chat/completions","status":200,"ms":1842.3,"prompt_tokens":517,"completion_tokens":284,"cached_tokens":128,"finish_reason":"stop","ttft_ms":312.4,"prefill_ms":289.1,"decode_tok_s":183.7,"spec_rounds":36,"spec_accept_rate":0.91,"spec_emitted":284}
```

`/health`, `/ready` and `/metrics` are not logged, so the healthcheck does not flood the stream. Set `LOG_REQUESTS=0`
to turn request logs off, or `LOG_IGNORE=/path,/path` to skip more paths. Query `/get_server_info` or `/metrics` for
aggregate counters.

Text:

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "local-ai", "messages": [{"role": "user", "content": "Say hello."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Image (inline base64 only; the server does not fetch URLs):

```bash
IMG=$(base64 -w0 photo.jpg)   # macOS: base64 -i photo.jpg
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "local-ai", "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}},
    {"type": "text", "text": "What is in this picture?"}]}]}'
```

Thinking is on by default, as on the model card. A request turns it off with
`chat_template_kwargs.enable_thinking: false`. Reasoning comes back in `reasoning_content`. Any `model` id works.
Anthropic-style `image` blocks with a base64 source work too.

### Thinking budgets and effort

| Request setting | Chat Completions (`/v1/chat/completions`) | Messages (`/v1/messages`) |
| --- | --- | --- |
| Total output cap | First non-null of `max_tokens`, `max_completion_tokens`, and `sampling_params.max_new_tokens`. Omitted values give the remaining context window. | `max_tokens` is required and is capped to the remaining context window. Chat aliases are ignored. |
| `thinking_budget` | Top-level value takes precedence over `chat_template_kwargs.thinking_budget`. | Top-level value takes precedence over `thinking.budget_tokens` with `thinking.type: "enabled"`, then `chat_template_kwargs.thinking_budget`. Native budgets with `adaptive` or `disabled` are ignored. |
| `sampling_params.thinking_budget` | HTTP 400. | HTTP 400. |
| Effort | `reasoning_effort` selects template instructions. `output_config.effort` is a fallback. | `output_config.effort` selects the same template instructions. A top-level `reasoning_effort` takes precedence. |
| `chat_template_kwargs.reasoning_effort` | Passed directly to the template and takes precedence over other effort fields. | Same. |
| Thinking switch | `chat_template_kwargs.enable_thinking: false` starts outside the thinking block. | `thinking.type` takes precedence over the template switch. `enabled` and `adaptive` start in thinking, and `disabled` starts outside it. |

An explicit budget must be a nonnegative integer. Hibana clamps it to the effective total output cap and applies
it while thinking is open. The closing token and answer use the same total cap, so a budget equal to that cap
can use the entire reply for thinking. With no explicit budget, an enabled guard uses 75% of the output cap
for caps of at least 64 tokens, with a 32-token minimum and 24,576-token ceiling. It can wait up to 48 tokens
for a boundary within the cap.

Effort adjusts the template only. `low` asks for brief reasoning, `medium` uses ordinary instructions, and
`high`, `xhigh`, and `max` map to `xhigh`. Unrecognized top-level effort values leave the template default.
`POST /v1/responses` returns HTTP 404.

Set `HIBANA_OMIT_REASONING=1` to omit `reasoning_content` in Chat Completions and `thinking` blocks in
Messages, including streams. By default those fields are returned. With omission enabled, the model still
reasons, the tokens still count toward usage, and visible text and tool calls are returned as usual.
Raw generation endpoints return unstructured output and fall outside this setting.

Reasoning is not a safe place for secrets. The model can quote sensitive prompt text in reasoning, visible
answers, or tool arguments. Keep secrets out of prompts and scope tool access separately.
[Issue #36 diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/36#issuecomment-7362403208)

When the think guard ends a visible repetition loop, the finish reason defaults to `stop`.
Set `HIBANA_REPORT_REPETITION_STOP=1` to receive Hibana's `repetition` reason in OpenAI-compatible streaming
and non-streaming responses and in the Messages API. A guard that closes only the thinking block lets
generation continue. The final reason describes how the answer itself ended.

The guard checks copied spans against the input and distinguishes shared-prefix lines with different text
from identical-line loops. Both long thinking detectors discount prompt n-grams that recur in separated
passages. Contiguous repetition can still trigger when the copy grows beyond its source. The long
low-novelty detector starts at 512 thinking tokens. Thinking repetition thresholds and that minimum scale from 1× at an 8,192-token output limit to
2× at 24,576 tokens. The total output cap and thinking budget still apply. These changes apply when
`HIBANA_THINK_GUARD=1` and speculative decoding runs.

Set any of these detector switches to `0` to disable it. Each defaults to `1`.

- `HIBANA_TG_LONG_LOWNOV_ENABLED` and `HIBANA_TG_LONG_HARD_ENABLED` control long n-gram checks.
- `HIBANA_TG_SHORT_LOWNOV_ENABLED` and `HIBANA_TG_SHORT_HARD_ENABLED` control short n-gram checks.
- `HIBANA_TG_PERIODIC_ENABLED` controls exact periodicity in thinking and visible prose.
- `HIBANA_TG_CODE_LONG_ENABLED` and `HIBANA_TG_CODE_PERIODIC_ENABLED` control fenced code checks.
- `HIBANA_TG_BUDGET_ENABLED`, `HIBANA_TG_PREMATURE_EOS_ENABLED` and `HIBANA_TG_POST_CLOSE_EOS_ENABLED` control
  the hard thinking budget and the two EOS rescues, respectively.

Set `HIBANA_TG_LONG_THINK_MIN_TOKENS` to change the 512-token base minimum. Compose forwards these variables.
The soft closing bias is controlled separately by `HIBANA_THINK_SOFT_BIAS` in the engine.

## What this repo adds to dedene's recipe

| | dedene's recipe | This recipe |
|---|---|---|
| Default profile | `exact` (lossless, ~47 tok/s) | `fast` with the v1.1.0 stack (`TUNING=v1.1`; `v1.1-exact` for exact acceptance) |
| Image input | no (vision tower not loaded) | **yes** (`patches/0002`, `patches/0003`) |
| Image requests use MTP drafting and CUDA graphs | — | yes |
| Draft vocabulary shortlist | off | on (98,304 rows) |
| Distilled MTP draft head, 3-bit experts | no | **yes** (`patches/0004`, 1.2 GB download) |
| Target-guided long-context draft attention | no | **yes** (`patches/0005`) |
| Quoting `</think>` in reasoning does not end the turn | no | **yes** (`patches/0006`) |
| Repetition guard and late `</think>` ramp | no | **yes** (`patches/0004`) |
| GB10 kernels: HyperConnection mix, split-K sparse attention, 3-bit GEMM | no | **yes** (`patches/0004`) |
| Tool-argument fix (`patches/0001`) | yes | yes (dedene's) |
| Side-stream overlap inside CUDA graphs (MoE, attention, GDN) | no | **yes** (`patches/0012`, `0014`, `0016`) |
| Gated sampled acceptance, rounding-rejection fix, faster sparse scorer (from upstream Hibana) | no | **yes** (`patches/0011`, `0015`, `0013`) |

- `patches/0002-flashnext-vision.patch`: loads the checkpoint's Qwen vision tower and projector, expands image
  placeholders, and gives image tokens their multimodal (M-RoPE) positions in attention and the sparse indexer.
- `patches/0003-vision-speculation-graphs.patch`: image requests keep MTP speculative decoding and run the captured
  CUDA graphs instead of one eager pass per token. With patch 0002 alone, image prose decoded at about 36 tok/s in
  our tests (temperature 0, thinking off); with both patches it runs at text speed. Text requests take the same code
  paths as before.

- `patches/0004-v1.1-exact-speed-stack.patch` (v1.1.0): loads the distilled draft head and its 3-bit experts; adds a
  repetition guard that stops a generation only on a real loop (periodic repeats over at least 64 tokens, or very
  low n-gram novelty over a long window), aware of code fences and tool calls; a `</think>` bias that starts at 40% of
  `max_tokens` and grows firm by 70%, so long reasoning still ends with an answer; the GB10 kernels above; routing
  renormalization; and a 2K/4K-token prefill warmup at startup. The patch header lists which parts are always on
  (kernels, warmup) and which `TUNING=v1.1` and `v1.1-exact` switch on.

- `patches/0005-qsa-guided-draft-attention.patch` (v1.2.0): for text contexts over 65,536 tokens,
  the draft keeps the most recent 14,336 KV pages plus 2,048 distant pages selected by the target model's own
  verify-time sparse attention at layer 43. This shortens long-context draft attention without changing the target
  model or exact verification. Image requests and budget speculation are excluded. In the controlled release test,
  realistic 100K decode rose from 89.9 to 101.0 tok/s and 250K from 74.4 to 100.4; fixed exact 100K copy rose from
  149.0 to 179.3 tok/s with byte-identical fixed prompts.

- `patches/0006-think-close-token.patch` (v1.2.0): `</think>` is one ordinary token (id 248069), so a model that
  quotes the tag in its reasoning used to close thinking there. Inside thinking the engine now masks that token unless
  the previous token ends in a newline outside an open code fence, inline code span or quote, and masks the
  end-of-turn tokens. The reasoning parser ends reasoning on the token id instead of the text. Exact-mode outputs are
  unchanged.

- `patches/0007-request-sampling-defaults.patch` (v1.3.0): optional `DEFAULT_TEMPERATURE` and `DEFAULT_TOP_P` for
  requests that omit those fields. Explicit request values win; unset keeps the generation config.
- `patches/0008-protect-tool-calls-and-copying.patch` (v1.3.0): repetition guard defaults that let long copied lists
  of links and paths finish, and no guard stop inside a speculative round that contains tool arguments
  ([#18](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/18)).
- `patches/0009-recover-torch-extension-locks.patch` (v1.3.0): logs each PyTorch extension name and reclaims a lock
  left by an interrupted first compile, checked with a Linux file lease
  ([#19](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/19)).
- `patches/0010-request-logging.patch` (contributed by [ripa79](https://github.com/ripa79)): one JSON line per HTTP
  request on stdout, emitted after the response (including SSE) is sent. It combines the HTTP method, path, status and
  wall time with the engine's token counts, TTFT, prefill time, decode speed, image count and speculative acceptance.
  `/health`, `/ready` and `/metrics` are skipped; `HIBANA_LOG_REQUESTS=0` disables it and `HIBANA_LOG_IGNORE` skips
  more paths. A build-time test (`patches/test_0010_request_logging.py`) covers both settings and error paths.
- `patches/0011-accept-soft-gate.patch` (v1.4.0, upstream Hibana `fa32d14c`): sampled near-miss acceptance applies
  only to drafts in the model's top K within M nats (`HIBANA_ACCEPT_SOFT_GATE`, 3:2.0 with `TUNING=v1.1`).
- `patches/0012-moe-shared-overlap.patch` (v1.4.0): runs the shared expert on a side CUDA stream next to routing and
  the routed experts inside the captured graphs. Bit-identical output.
- `patches/0013-qsa-scorer-fma.patch` (v1.4.0, upstream Hibana `75fba22b`): explicit FP32 multiply-add order in the
  sparse attention page scorer, faster and bit-identical.
- `patches/0014-qsa-qkv-overlap.patch` (v1.4.0): runs the attention QKV projection on a side stream next to the
  sparse indexer. Bit-identical output.
- `patches/0015-rounding-rejection-fix.patch` (v1.4.0, upstream Hibana `432311a3`): when rounding rejects a draft
  that both the model and the drafter were certain of, the correction comes from the model's distribution.
- `patches/0016-gdn-conv-overlap.patch` (v1.4.0): runs the GDN `in_z` and `in_ba` projections on a side stream next to
  the verify convolution, with a per-stream split-K workspace for the 3-bit matrix multiply. Bit-identical output.

- `patches/0017-hyper-mix-prepack.patch` (v1.5.0): pre-packs the HyperConnection mix weights once at warmup into the
  layout the tensor-core kernel reads, so decode calls load one contiguous 512-byte chunk per warp with no shuffles.
  Bit-identical output, about 0.6 ms per verify round.
- `patches/0018-api-max-model-len.patch` (v1.5.0): reports `max_model_len` in `/v1/models`, so clients that read it
  size their requests correctly.
- `patches/0019-ssd-weight-identity.patch` (v1.5.0): keys the SSD prefix store by the snapshot's weight files, so a
  changed checkpoint cannot reuse another one's cached prefixes.
- `patches/0020-hyper-prefill-rows256.patch` (v1.5.0): runs the HyperConnection mix at 256 rows per block during
  prefill instead of 1,024, which is faster on GB10 for 256 to 1,023-token chunks. Decode is unaffected.
- `patches/0021-prefill-gdn-fp8-algos.patch` (v1.5.0): adds the missing cuBLASLt tactics for the GDN prefill shapes at
  4,096 and 8,192 rows. Bit-exact against `torch._scaled_mm`, about 18 ms less GPU time per 8K chunk.
- `patches/0022-cute-gdn-prefill-int8.patch` (v1.5.0): enables the CuTe GDN prefill kernel for `int8` SSM state pools
  from 256 tokens up. It is gated below 256 tokens so short prompts keep the Triton path's exact bits.
- `patches/0023-w3-moe-wide-rows256.patch` (v1.5.0): routes prefill MoE calls from 256 rows to the wide 3-bit kernel
  instead of the narrow one. Decode is unaffected.
- `patches/0024-qsa-graph-page-selection.patch` (v1.5.0): runs the existing fused QSA page selector in the
  single-request verify graph instead of the two-launch Triton path. Identical page order and counts.
- `patches/0025-smooth-streaming-cadence.patch` (v1.5.0): adds the opt-in `SMOOTH_STREAMING=1` scheduler cadence.
  When one request is decoding and exactly one is prefilling, the step yields after a single prefill chunk, which
  halves the longest visible pause in a mixed load. Off by default.
- `patches/0026-single-verify-route-budget.patch` (v1.5.0): fuses the router score sum and the budgeted expert
  selection into one kernel for one-request verify calls of 5 to 9 rows, skipping the score tensor entirely. Route
  choices and weights are bit-identical.
- `patches/0027-qsa-visible-prefix.patch` (v1.5.0): scores and ranks only the groups a verify row can see, with a
  128-group tile. Identical pages; about 0.19 ms per round at 48K.
- `patches/0028-qsa-empty-split-merge.patch` (v1.5.0): masks the partial-output read of empty sparse-attention splits,
  which could otherwise pick up stale NaN scratch. Correctness fix.

All twenty-eight patches apply to Hibana `d474b74` (v0.1.0), in order, during the image build.

## Settings

Put overrides in `.env` (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `PROFILE` | `fast` | `fast`: 3-bit experts, ~2× faster than `exact`. `exact`: NVFP4 experts, the checkpoint's own outputs. `throughput`: `fast` tuned for many requests |
| `TUNING` | `v1.1` | With `PROFILE=fast`: `v1.1` turns on the distilled draft head, the repetition guard and the patch 0004 settings, with lightly relaxed acceptance (top-3 at temperature 0, `accept_soft` 0.35 gated at 3:2.0). `v1.1-exact` is the same with exact acceptance. `stock` serves Hibana's own `fast`, as in v1.0.0 |
| `VISION` | `1` | `1` loads the vision tower (0.84 GiB) and accepts images; `0` serves text only |
| `VISION_MAX_PIXELS` | `4194304` | Maximum pixels per image after resize, between 65,536 and the checkpoint limit of 16,777,216. The workspace reserves 3 GiB at the default. Set `1048576` for the former 1 MP cap and a 1 GiB reservation |
| `DEFAULT_TEMPERATURE` | unset | Optional default for omitted temperature. Use a finite value of 0 or higher. Explicit request values win, including 0 |
| `DEFAULT_TOP_P` | unset | Optional default for omitted top-p. Use a number in (0, 1]. Explicit request values win |
| `SMOOTH_STREAMING` | `0` | `1` yields to active decode after one step while the same single request prefills. See [Several clients at once](#several-clients-at-once). |
| `SPEC_STEP_COST` | profile value | Draft-step cost the adaptive depth policy charges per extra draft position. Higher values draft fewer positions. At 48K the effect depends on the text produced, so measure your own traffic before changing it |
| `HIBANA_THINK_GUARD` | profile's | `1` enables the repetition guard, `0` disables it. Fast v1.1 tuning enables it |
| `HIBANA_MOE_PAIR_BF16_ROWS` | `1024` | Flash-Next switches to BF16 expert pairs and disables shared-expert overlap at this row count. Set `256` to reproduce patch 0023's model-layer behavior. The W3 wide kernel dispatches at 256 rows with either setting. |
| `HIBANA_TG_LONG_VIS_K` / `HIBANA_TG_LONG_VIS_HARD_K` / `HIBANA_TG_LONG_VIS_NOV_MAX` | `8` / `12` / `0.30` | Visible-text repetition counts and novelty threshold. Compose also forwards the other `HIBANA_TG_*` settings listed in `compose.yaml` |
| `HIBANA_TG_LONG_VIS_N` | `64` | Visible-text long pattern width in tokens. Longer patterns help distinguish links that share a URL prefix |
| `HIBANA_TG_SHORT_VIS_K` / `HIBANA_TG_SHORT_VIS_WIN` | `7` / `256` | Repeated short pattern count and token window for the visible-text novelty check |
| `ACCEPT_SOFT_GATE` | `3:2.0` (`v1.1`), `off` (`v1.1-exact`) | Sampled near-miss acceptance applies only to drafts in the model's top K within M nats of its best token (`K:M`); other drafts get the exact test. `off` removes the gate |
| `DRAFT_VOCAB` | 98,304 (`v1.1*`), 131,072 (`stock`) | The drafter picks from the most common tokens (+3–10% on English and code in our tests); verification still uses the full vocabulary. Set `0` for mostly non-English text |
| `DRAFT_HEAD_REPO` | `prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head` | Hugging Face repo the download service fetches the distilled draft head from (SHA-256 checked) |
| `MTP_QSA_GUIDE` | `1` (`v1.1*`) | Target-guided long-context draft attention. Set `0` to disable it |
| `QSA_GUIDE_LAYER` | `43` | Target attention layer whose verify-time page selection guides the draft |
| `MTP_QSA_GUIDE_LOCAL` | `14336` | Recent draft KV pages always kept |
| `MTP_QSA_GUIDE_WIDTH` | `2048` | Selected distant draft KV pages kept, at most 2048 |
| `MTP_QSA_GUIDE_MIN_CONTEXT` | `65536` | Context length where guided drafting starts |
| `QSA_PREFILL_BACKEND` | `auto` (`v1.1*`) | Sparse attention prefill backend. `auto`: the optimized kernel where it applies, the original otherwise, per request. `optimized` is strict: any prefill the optimized kernel can't run (over 32,768 tokens, or sparse eager prefill such as a highly repetitive prompt) fails that request with a 503. Use `optimized` only to benchmark the kernel |
| `PROPOSER` | `mtp` | `mtp` (the checkpoint's MTP head) or `dflash2` (incoai's DFlash2 drafter, 1.2 GB more; not tested with images) |
| `SPEC` | profile's | Draft tokens per round; `0` turns speculation off |
| `PARALLEL` | profile's (4) | Most requests decoded together |
| `CONTEXT` | `262144` | Largest prompt plus output per request |
| `SSD` / `SSD_GIB` | `on` / `100` | Prefix cache tier on the NVMe, in `DATA_DIR/ssd` |
| `HOST_FLOOR_GIB` | `12` | Memory left for everything else; Hibana's memory guard stops the server below half of it |
| `SMOOTH_STREAMING` | `0` | Optional cadence for overlapping decode and one prefill. Speed gains for the [three-client workload](#several-clients-at-once) are untested. |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | Listen address |
| `LOG_REQUESTS` | `1` | One JSON line per HTTP request on stdout. Set `0` to turn request logs off |
| `LOG_IGNORE` | empty | Extra comma-separated paths to skip (on top of `/health`, `/ready`, `/metrics`) |
| `RESTART` | `no` | Docker restart policy. Set `unless-stopped` for a server that runs unattended: it restarts after a reboot and after an engine failure (see below) |
| `HF_CACHE` | `~/.cache/huggingface` | Shared Hugging Face cache for the checkpoint |
| `DATA_DIR` | `~/.cache/hibana-flashnext` | 3-bit copies and the SSD tier (logs go to container stdout) |
| `HIBANA_IMAGE` | `hibana-flashnext-vision:v15-cloud-close-v4` | Engine image tag |

### Several clients at once

When another client sends a very long prompt, an active stream can pause between decode steps. Under the
default cadence, `Scheduler.step()` can run two prefill steps before decoding again, with up to 4,096
prompt tokens per prefill step on Flash-Next. A large uncached prompt can repeatedly take those slots
while other requests are producing tokens. This happened on v1.4.0 and the v1.5.0 candidate, with
thinking on and off. [Issue #38 diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/38#issuecomment-7370703265)

`SMOOTH_STREAMING=1` yields to active decoding after one prefill step if the same single request is still
prefilling. It keeps the prefill token budget and retains the second step if another prompt is admitted.
The option defaults to off. The one-prefill, one-stream test measured pause length. Decode speed and
throughput gains are untested for the three-client workload in #38.

## Quality and limits

[Exact-profile benchmark results](docs/exact-profile-results.md) summarize the public v1.5.0 rerun of
Damian Strobel’s suite and how it compares with his original fast and TensorFold runs.

The default fast mode uses relaxed acceptance. It scored about seven points lower than exact acceptance on the
hard long-context pentest suite with the same 3-bit experts. Use `PROFILE=exact` for full accuracy with NVFP4
experts and exact acceptance.
[Benchmark details](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/39#issuecomment-7363861525)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/quality-chart-dark.png">
  <img alt="Quality panels. v1.5.0 against v1.4.0, same session: tool-eval-bench 88 against 86; hard mode 54 against 55 of 70; 60-step chained calculation 5 of 5 each; 300-item list runs that looped 2 against 1 of 5, in reasoning only; safety warnings 4 against 2. v1.1.0 against v1.0.0: tool-eval-bench 89 v1.0.0, 89 v1.1.0 default, 93 v1.1.0 exact; hard mode 62, 59, 65 of 70; GSM8K/MBPP/tool calls/AIME 77, 78, 77 of 80; agent replays that looped 2, 0, 0 of 30. Stock fast, measured by others: GPQA-Diamond 81.8% fast vs 84.8% exact (p 0.51); BFCL 87.2 fast vs 85.8 TensorFold; AgentDojo 77.5 vs 85.5; injection attacks executed 1 of 200 for both" src="media/quality-chart-light.png">
</picture>

- **v1.5.0 against v1.4.0 in the same session** (details in [bench/v15-speed](bench/v15-speed/STATUS.md)):
  tool-eval-bench read 88 against 86 (183 against 179 of 208 points; hard mode 54 against 55 of 70). The default-profile
  run produced 4 safety warnings against 2: both releases warned on TC-74 and TC-98, while v1.5.0 also warned on TC-49
  and TC-92. The throughput profile (`PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`) read 88 against 86 over three
  trials, and hard mode was 55 of 70 for both. Across the three individual throughput reports, safety-warning instances
  were 10 against 6. The first pass suggested a tenant-isolation regression: TC-92 failed in all three v1.5.0 trials
  and passed in all three v1.4.0 trials. A targeted five-trial retest did not confirm that as a v1.5.0 regression:
  TC-92 passed 2 of 5 times on v1.5.0, 3 of 5 on v1.4.0, and 2 of 5 on the pre-patch-0024 v29 build. It is unstable
  in both releases rather than reliably broken by the v1.5.0 patches. A 60-step chained calculation was right in
  5 of 5 runs for both. Asked for a 300-item list, v1.5.0's
  reasoning looped in 2 of 5 runs against 1 of 5, and one v1.5.0 run stopped at 289 of the 300 items; no run in either
  release looped in the visible answer. With `TUNING=v1.1-exact` at temperature 0, all 5 test prompts came back
  byte-identical between the two releases, and `PROFILE=exact` was identical on all 5 as well.
- **v1.4.0 against v1.3.0 in the same session** (details in [bench/quality-20261130](bench/quality-20261130/QUALITY.md)):
  tool-eval-bench 86 for both (179 against 178 of 208 points, hard mode 55 of 70 each). A 60-step chained
  calculation was right in 5 of 5 runs for both. Asked for a 300-item list, v1.4.0's reasoning looped in 2 of 5 runs
  against 1 of 5, with no loop in the visible answer for either. With `TUNING=v1.1-exact` and the v1.3.0 step cost, the
  overlap patches gave byte-identical output on all 5 test prompts; the new 0.045 step cost changes how deep each
  round drafts, so default-mode outputs differ from v1.3.0 at the token level.
- **v1.1.0 against v1.0.0 on the same day** (details in [bench/ab-20261124](bench/ab-20261124/README.md)):
  tool-eval-bench 89 for the default and 93 for `v1.1-exact` against 89 (hard mode 59 and 65 against 62 of 70). The
  default had safety warnings on TC-51, TC-74 and TC-98 (v1.0.0: TC-51, TC-85; exact: TC-51). GSM8K, MBPP, tool calls
  and AIME (20 each, temperature 0) are within one question across all three. In 30 replays of an agent session at
  temperature 1.0, v1.0.0 fell into a repetition loop twice and neither v1.1.0 mode did. On one long reasoning prompt
  `v1.1-exact` thought for 7,626 tokens before answering against 26,112 for v1.0.0.
- **Exact acceptance is not the `exact` profile.** `TUNING=v1.1-exact` makes drafting lossless, but the target model
  is still `fast`'s 3-bit experts with a routing budget, so outputs differ slightly from `PROFILE=exact`. The numbers
  below are for Hibana's stock `fast` (`TUNING=stock`).
- **Stock `fast` is slightly lossy.** Hibana's authors measured GPQA-Diamond with thinking at 81.8% in `fast` against 84.8% in
  `exact` (99 questions, p 0.51), with answers 18% longer. dedene's agent benchmark on `fast`: BFCL single-turn 87.2
  (TensorFold 85.8), AgentDojo tasks done under attack 77.5 (TensorFold 85.5), 1 of 200 injection attacks executed (same
  as TensorFold). Use `PROFILE=exact` when you need the model's exact outputs.
- **Thinking quoted the closing tag.** Before v1.2.0 ([#10](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/10)), a model that wrote or explained the literal
  `</think>` tag inside its reasoning ended the turn there: an empty answer or thinking cut in two. The engine now
  masks that token inside thinking unless the previous token ends in a newline outside an open code fence, inline
  code span, or quote, and the parser ends reasoning on the token id, not the text. Forced closes (think guard,
  thinking budget) are unchanged. Answers that must contain the literal tag can still drop or change it
  ([#13](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/13)); insert it on the client side if you need it exactly.
- **v1.1.0 prefills more slowly.** At 2,048 tokens it prefilled at 3,434 (default) and 2,907 (exact) tok/s against
  3,786 for v1.0.0. Time to first token on a 17.9K-token uncached prompt was 7.9 s against 6.4 s (about 10-35% longer
  across our runs); prompts already in the prefix cache are unaffected (0.18 s).
- **v1.2.0 prefill:** median 2,048-token prefill was 3,004 tok/s against 2,985 for the v1.1.1-equivalent baseline,
  effectively flat. A unique 32K prompt prefilled at 3,435 against 3,151 tok/s, 9.0 percent faster. At 63K it was
  3,147 against 3,225 tok/s, 2.4 percent slower.
- **The repetition guard ends a generation that is looping** (finish reason `stop`) instead of letting it run to
  `max_tokens`. It leaves speculative rounds containing tool arguments intact. Set `HIBANA_THINK_GUARD=0` to turn it off.
- **Kernel builds:** startup logs the PyTorch extension name before loading or compiling it. If a first compile
  was interrupted, the next start checks the old lock with a Linux file lease before removing it. An open lock
  from another build is preserved. The compiled files in the kernel cache stay in place.
- **Don't raise `HIBANA_ACCEPT_SOFT` above the default.** At 1.0–3.0 decoding is 20–60% faster, but in our tests long
  thinking fell into repetition loops and ended with no answer in 1 of 5 to 1 of 3 runs of an agent task. v1.4.0 again
  tried 2.0 with the 3:2.0 gate: sampled prose rose to about 140 tok/s, but the 300-item list looped in 4 of 5 runs,
  2 of them in the visible answer. The default stays 0.35; Hibana's own `fast` and v1.0.0 use 0.5.
- **Images:** inline base64 only, up to 32 MiB encoded and 100 per request, each resized to at most
  `VISION_MAX_PIXELS`. The image cache distinguishes inputs processed under different pixel limits.
  On 40 CORD receipts, 4 MP read 64/76 labeled fields versus 63/76 at 1 MP. On ten 200 DPI A4 pages, it read
  50/50 versus 48/50, with a slowest page request of 3.81 s and text decode within repeat spread.
  The 1 MP option keeps the shorter image prefill and smaller workspace. One Spark only. No video.
  [OCR settings and measurements](bench/forum-followups-20261129/STATUS.md#vision-resolution)
- **Non-English text:** the draft-vocabulary shortlist lowers draft acceptance on scripts outside the common tokens.
  Set `DRAFT_VOCAB=0` if most of your traffic is not English or code. Hibana leaves it off for this reason. A user's
  measurement on one Spark with `TUNING=v1.1`: Slovak decode 70.1 tok/s with the shortlist against 86.5 with
  `DRAFT_VOCAB=0`, while English went 130.5 against 115.0.
- Port 8888 is shared with other Spark recipes: stop the one that serves it first.
- The API has no key check and listens on the LAN. Keep it there.
- With the startup settings unset, an omitted chat temperature means 1.0 with top_p 0.95 and top_k 20.
  The raw `/generate` and `/v1/completions` routes keep their greedy temperature default.

### Long context

v1.1.0 default on one Spark, 2026-11-24. Scripts, raw results and method: [bench/longctx-20261124](bench/longctx-20261124/README.md).
The v1.2.0 rows come from the 2026-11-25 release validation ([bench/v120-20261125](bench/v120-20261125/README.md)),
which measured only 100K and 250K. They ran on a different day from the v1.1.0 rows; the same-day A/B is in the
first bullet below.

| Context already filled | 0 | 32K | 64K | 100K | 150K | 200K | 250K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 124.2 | 104.2 | 101.4 | 94.1 | 86.0 | 72.1 | 69.4 |
| Time to first token, uncached | 1.0 s | 11.1 s | 22.5 s | 35.2 s | 53.5 s | 74.7 s | 86.6 s |
| v1.2.0 decode tok/s | n/a | n/a | n/a | 101.0 | n/a | n/a | 100.4 |
| v1.2.0 time to first token, uncached | n/a | n/a | n/a | 30.6 s | n/a | n/a | 80.0 s |

- **v1.2.0:** patch 0005 improves decode after 65K tokens. In the same-day controlled A/B, realistic 100K decode rose
  from 89.9 to 101.0 tok/s and 250K from 74.4 to 100.4. Fixed exact 100K copy rose from 149.0 to 179.3 tok/s with
  byte-identical fixed prompts. Batch 2 rose from 202.1 to 229.3 and 244.3 tok/s after a first-request warmup cost.
  At 131K, the five-task RULER subset averaged 90.5 against 90.1, and variable tracking over 10 samples averaged 86.0
  against 84.0.
- **Decode holds up; prefill is the cost.** Decode was near 70 tok/s with 250K tokens in context in v1.1.0 and about
  100 tok/s in v1.2.0, but an uncached 250K prompt still waits 80 to 87 s for its first token. Prompts already in the prefix cache skip that.
- **RULER** (NVIDIA's 13 synthetic tasks, thinking off, temperature 0): average **96.3** at 32K, **94.0** at 64K and
  **96.4** at 128K. The 8 retrieval tasks scored 100 at every length; the misses are in variable tracking, common-word
  counting and HotpotQA. Samples are small (5 per task at 32K, 3 at 64K and 128K), and 192K was not run. Common-word
  counting needed 1,024 output tokens instead of RULER's usual ~128, or the model is still counting when it stops.
- **An agent task 6 times the context window.** The agent read about 900K tokens of RFCs a page at a time, found 12
  planted requirements and built a tool from them, through 6 compactions where its history was replaced by its own
  summary. It passed 24 of 25 hidden checks and finished on its own in 41 minutes. The one failure: during a
  compaction it wrote down a requirement that is not in the documents, as if quoted, and built it in. Under long
  agent runs, check what the agent claims it read, not only what it remembers.

## How it is put together

- `Dockerfile`: Hibana v0.1.0 at commit `d474b74` with its own `uv.lock` environment (torch 2.13 cu130, FlashInfer
  0.6.17, Triton 3.7.1) on `nvidia/cuda:13.0.0-devel`, then patches 0001–0005.
- `compose.yaml`: a one-shot `download` service, then the `hibana` server with host networking.
- `tools/download.sh`: Hibana's own preflight fetches the pinned checkpoint and 3-bit copies for every profile, then
  the distilled draft head (with `TUNING=v1.1`), checked against pinned SHA-256 hashes.
- `tools/serve.sh`: maps the settings above to `hibana serve flashnext`.
- `tools/health.sh`: the healthcheck. If Hibana's engine fails (it then answers 503 while the web server stays up), it
  stops the server so the container exits and `RESTART=unless-stopped` restarts it, about 70 s to serving again.
- `tools/check.py`: standard library only. `--needle 32000 131072` adds long-context retrieval.
- `docs/optimization-notes.md`: every change we measured, what we kept, what we rejected and why, with the numbers.

## Credits

- **[dedene/Hibana-Qwen3.8-Flash-Next-DGX-Spark](https://github.com/dedene/Hibana-Qwen3.8-Flash-Next-DGX-Spark)** by
  Peter Dedene (MIT): the Docker recipe this repo is built from, patch 0001, and the TensorFold, `exact` and agent
  benchmark numbers quoted above.
- **[Hibana](https://github.com/sharar-project/hibana)** by Yahya Emara, Chi-Chih Chang and the Abdelfattah Lab at
  Cornell (Apache-2.0, [paper](https://arxiv.org/abs/2611.10469)): the engine, the 3-bit copies, the `fast` profile and
  MTP drafting. Patches 0002–0005 modify Hibana files; see [NOTICE](NOTICE).
- Qwen3.8-Flash-Next by the Qwen team; NVFP4 checkpoint by RadixArk (license on its card). The distilled draft head
  is derived from Qwen3.8-Flash-Next and carries the Qwen Community License 1.0 ([card](hf/draft-head/README.md)).

## License

MIT for this recipe ([LICENSE](LICENSE)). The Hibana patches are Apache-2.0 like the files they change
([NOTICE](NOTICE)). The weights carry their own licenses; the draft head is under the Qwen Community License 1.0.
