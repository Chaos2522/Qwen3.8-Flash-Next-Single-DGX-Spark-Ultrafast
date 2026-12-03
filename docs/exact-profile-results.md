# Damian Strobel’s suite on the exact profile

The public v1.5.0 diagnosis ran `PROFILE=exact` on candidate image `d474b74d-v34` with NVFP4 experts and
exact speculative acceptance. The fast and TensorFold columns use Damian’s December 1, 2026 results.
Fast used v1.4.0 (`d474b74d-v20`, `TUNING=v1.1`) with 3-bit experts and relaxed acceptance. MiaAI-Lab
TensorFold used NVIDIA’s 4-bit QAD checkpoint with an abliteration overlay on a second Spark. Differences
in checkpoints, builds, and harnesses limit direct comparisons.
[Public results in issue #42](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/42#issuecomment-7363861827)

| Suite | Fast v1.1 (original) | `PROFILE=exact` (v1.5.0 candidate) | TensorFold (original) |
| --- | --- | --- | --- |
| Short questions | 93/100 | 30/35 on a reconstructed proxy. Fast scored 29/35 on the same proxy. | 97/100 |
| 20K-word essay, words produced | 34,175 and 30,734 (both hit the cap), then 3,331 | 11,128 cold and 12,702 warm | 17,909 |
| 100K-word essay, words produced | 22,473, 2,371, 1,708 | 9,873, 11,897 | 3,680 |
| Python RelayPlan | Failed, modules missing | Failed, modules never written | Tests passed, grading failed |
| Go LeaseQueue | Failed, files missing | No write issued before the output cap. Go tests unavailable on the runner. | Passed |
| Laravel LedgerHook | Passed | Passed | Passed |
| Long three-client lane | About 464.7 s wall time | Three waves at 279.2, 284.8 and 274.3 s. 6 of 9 jobs passed exact or semantic checks. | 400.5 and 401.7 s wall time. 4 of 9 passed. |
| Pentest, thinking off (/45) | 33 | 38, 37, 37 (mean 37.3) | 32 |
| Pentest, low / medium / xhigh (/45) | 35 / 35 / 29 | 40 / 38 / 33 (one run per level) | 34 / 41 / 39 |
| Six agents, low / medium / xhigh (/78) | 67 / 57 / 46 | 73.1 / 75.0 / 26.0 (one run per level). Five of six xhigh stages hit the output cap. | 65 / 68 / 71 |

The original 100 short questions, coding fixtures, and lane generator were unavailable, so the diagnosis
used equivalents. The essay and lane request shapes also differed. The exact lane used three waves of
three requests. The original used 15 requests. The wall times describe the runs as conducted.

## Linked issues

- **#24 · Long-output repetition.** The exact profile reproduced reasoning loops. Four of five 300-line
  list runs hit the output cap. [Issue #24](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/24#issuecomment-7363860830)
- **#33 · Effort.** The xhigh score dropped on exact too. In those runs reasoning used up the token budget.
  The exact configuration ran without the think guard. [Issue #33](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/33#issuecomment-7363861186)
- **#37 · Missing files.** The Python and Go runs left required files unwritten on exact. The Go write
  turn exhausted its output cap before issuing a tool call. [Issue #37](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/37#issuecomment-7362432209)
- **#38 · Concurrent decode.** The exact rerun recorded wall times on the reconstructed lane. The separate
  scheduler diagnosis traced fast-profile pauses to overlapping long prefills on both releases. The
  exact three-client speed spread was unverified in the published results.
  [Issue #38](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/38#issuecomment-7370703265)
- **#39 · Long-context pentest.** The original fast exact-acceptance configuration scored 26/45 against
  default fast’s 33/45 in single runs. On the candidate, the three-run means were 35.7 for fast with
  exact acceptance, 28.3 for default fast, and 37.3 for the exact profile.
  [Issue #39](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/39#issuecomment-7363861525)
