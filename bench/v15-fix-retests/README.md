# v1.5 Spark retests

These commands reserve `/tmp/spark-gpu.lock`, start their own server on loopback and stop it after the run.
Run on a reserved Spark with the gateway and other GPU workloads paused, a populated model cache, and a free
port. Each runner stops when system `MemAvailable` falls below 12 GiB and saves the lowest observed value.
Results directories must be fresh. Stopped containers, build images and logs remain available for inspection.

For #24, #33 and #40, build the v1.5 candidate image beforehand. The scripts default to the recipe's v37 image.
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
  Use `--moe-pair-rows 1024` with the corresponding variant image and a fresh output directory for a paired
  comparison. Use the full suites to compare warnings, since the isolated trial histories differ.
- **#25** carries over the Hibana draft's historical build scan and patch-0004 bisect. It uses the five-scenario
  warm sequence by default and saves trial scores and the first failing build or patch group. The exact
  reporter binary is `3.1.1.dev5+g3dde22497`. To use the publicly available diagnosis build instead, add
  `--tool-eval-version 3.1.1.dev4+ga53ff61de`; the receipt records that difference. See [the build inventory](TC87-CHANGES.md).

The pinned public tool-eval-bench checkout is
[`a53ff61de`](https://github.com/SeraphimSerapis/tool-eval-bench/tree/a53ff61def131b2a41693e8ce3645b3bd173c65d).
The retests write `summary.json`, incremental result files and per-server logs under the output directory.
All runtimes are estimates for a reserved Spark. Historical builds can spend additional time compiling kernels.
