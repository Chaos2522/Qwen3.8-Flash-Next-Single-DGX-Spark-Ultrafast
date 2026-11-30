# Quality Check Report (quality-20261130)

Date: 2026-11-30 5:56 PM ET
Branch: `goal/speed-20261130`
Reference: `v1.3.0` (`hibana-flashnext-vision:d474b74d-v12` + `v1.3.0:tools/serve.sh`)
Candidate: `goal/speed-20261130` (`hibana-flashnext-vision:d474b74d-v20` + branch `tools/serve.sh`)

## Test 1: Lossless Check (`temperature=0`, `TUNING=v1.1-exact`, `PROFILE=fast`)

Stopped after Test 1 per the stop rule ("If they aren't, report which prompt and stop to tell me").

| Prompt | Reference tokens | Candidate tokens | Byte-identical? | First divergence |
|---|---|---|---|---|
| `prose_1` | 185 | 153 | **MISMATCH** | Char 129 (`moon’s` vs `moon's`) |
| `prose_2` | 211 | 218 | **MISMATCH** | Char 5 (`Elias’s breath...` vs `Elias adjusted...`) |
| `code_1` | 407 | 405 | **MISMATCH** | Char 365 (`longest strictly increasing` vs `longest increasing`) |
| `code_2` | 512 | 512 | **MISMATCH** | Char 127 (`to maintain order and a hash map` vs `and a hash map to achieve`) |
| `tool_1` | 68 | 68 | **IDENTICAL** (ignoring random `tool_calls[0].id` UUID) | None in arguments or function name |

### Likely cause

In `PROFILE=fast` with `MOE_BUDGET=18:64`, changing `HIBANA_SPEC_STEP_COST` from `0.055` to `0.045` changes the adaptive verify depth `d` on a round, which changes the number of rows `M = d + 1` sharing the 18-expert layer budget and therefore changes expert routing and logits even under `TUNING=v1.1-exact`. Patches 0012, 0013, 0014, and 0016 have not yet been isolated from `HIBANA_SPEC_STEP_COST=0.045`.

## Tests 2 and 3

Not run; stopped after Test 1 mismatch as instructed.
