# v1.5 Spark retests

These commands reserve `/tmp/spark-gpu.lock`, start their own server on loopback and stop it after the run.
Run on a reserved Spark with the gateway and other GPU workloads paused, a populated model cache, and a free
port. Each runner stops when system `MemAvailable` falls below 12 GiB and saves the lowest observed value.
Results directories must be fresh. Stopped containers, build images and logs remain available for inspection.

The combined runner builds the v1.5 decisions image and uses it for both MoE settings. From the recipe root on the Spark:

```sh
tools/v15_spark_run.sh --out ./results/v15-decisions
```

Add `--dry-run` to print the plan. The combined run takes an estimated 4–10 hours with cached images and weights.
It records the running `hibana-flashnext` image ID, Compose stack and llama-swap state, pauses serving and builds
once using Docker's existing cache. It runs #40 twice, at 1024 and then 256, followed by #24 and #33. Each #40 arm
confirms the effective cutoff and measures engine TTFT for the same uncached 561-token prompt. On completion or
benchmark failure the runner stops its test containers, restores the original service and verifies a chat response
from the recorded image. It writes `summary.md` and JSON receipts, including partial results on abort.

Use `--serving-container` and `--restore-model` if the serving names differ. The default llama-swap check uses
`qwen3.8-flash-next-hibana-fast` on loopback port 30002. For a standalone container, set `--gateway-unit ''`
and supply `--restore-url` if it serves on a port other than 8888. Start with the service running so the
runner can record and verify what it restores.

When running #24, #33 or #40 individually, build the candidate image beforehand. The scripts default to
`hibana-flashnext-vision:v15-cloud-close-v4`.
Set `--image` to select another local build. `--hf-cache`, `--data-dir` and `--port` override the normal Spark
paths and port 18889. The optional `--dry-run` records the plan without starting a server.

| Issue | Command from the recipe root | Expected elapsed time |
| --- | --- | --- |
| #24 | `./bench/v15-fix-retests/issue24-long-output.sh --out ./results/issue24` | 45–120 minutes |
| #33 | `./bench/v15-fix-retests/issue33-agent-effort.sh --out ./results/issue33` | 60–150 minutes |
| #40 | `./bench/v15-fix-retests/issue40-tool-eval.sh --out ./results/issue40` | 60–150 minutes |
| #25 | `./bench/v15-fix-retests/issue25-tc87.sh --recipe . --hf-cache ~/.cache/huggingface --data-dir ~/.cache/hibana-flashnext --port 18889 --out ./results/issue25` | 2–6 hours with cached images or 4–10 hours with cold builds |

- **#24** sends a 300-step list and a 20,000-word essay five times each on fast and exact. The recipe reports
  finish reasons, ordered list completion, word counts and repeated 20-word spans. Keep the raw responses
  to distinguish actual loops from repeated phrases and ordinary cap hits.
- **#33** runs six synthetic long-context tasks with up to three concurrent agents, at low, medium and xhigh
  effort with two repeats. A simulated lookup and write exercise the tool round trip, and a deterministic
  check verifies the final total. The published diagnosis used different fixtures. These results are a proxy
  for the reported effort inversion and retain per-turn usage, calls and finish reasons.
- **#40** uses tool-eval-bench `3.1.1.dev4+ga53ff61de` and the same fast, no-thinking, seed-42 setup as the prior
  paired comparison. It makes five trials per named scenario and three separate full 104-scenario runs.
  Use `--moe-pair-rows 1024` and `--moe-pair-rows 256` on the same image with separate output directories for
  a paired comparison. Add `--ttft-561` to collect engine TTFT for an uncached prompt. Use the full suites to
  compare warnings, since the isolated trial histories differ.
- **#25** carries over the Hibana draft's historical build scan and patch-0004 bisect. It uses the five-scenario
  warm sequence by default and records trial scores and any localization the results support. The exact
  reporter binary is `3.1.1.dev5+g3dde22497`. To use the publicly available diagnosis build instead, add
  `--tool-eval-version 3.1.1.dev4+ga53ff61de`; the receipt records that difference. See [the build inventory](TC87-CHANGES.md).

The pinned public tool-eval-bench checkout is
[`a53ff61de`](https://github.com/SeraphimSerapis/tool-eval-bench/tree/a53ff61def131b2a41693e8ce3645b3bd173c65d).
The retests write `summary.json`, incremental result files and per-server logs under the output directory.
All runtimes are estimates for a reserved Spark. Historical builds can spend additional time compiling kernels.

### CPU tokenizer replays for #34 and #43

Use a Python environment with the patched Hibana on its import path and `pytest` installed. Download only the
tokenizer from the pinned RadixArk snapshot, or point the test at an existing copy of that snapshot's
`tokenizer.json`. No weights or GPU are needed.

```bash
mkdir -p /tmp/flashnext-tokenizer
curl -fL https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/resolve/7b719225242aacd3dbd3f9407468c2ee9a9d2594/tokenizer.json \
  -o /tmp/flashnext-tokenizer/tokenizer.json
QWEN_FLASHNEXT_TOKENIZER_DIR=/tmp/flashnext-tokenizer \
  python -m pytest -q patches/test_0033_tokenizer_guard.py
```
