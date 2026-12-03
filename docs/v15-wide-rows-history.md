# Patch 0023 and BF16 pair output

The history supports an unintended model-layer precision change. Patch 0023 intentionally enabled the wide
W3 kernel schedule for 256–1023 rows. The evidence for that patch discusses weight reuse and time to first
token. BF16 pair output for that row range follows from a shared constant, and the patch history records no
decision to expand the BF16 range.

1. Hibana's wide schedule started at 1024 rows in `ff1f31e`. It assigns each expert pass its own block so
   concurrent passes can reuse streamed weights. The commit describes the kernel schedule as bit-identical.
   [Wide-kernel commit](https://github.com/prestonlogan/hibana/commit/ff1f31eedfe9a01d3963ad23f73555d40d241acb)
2. In `496f18e`, Hibana explicitly introduced BF16 expert-pair outputs for prefill calls at 1024 rows or more
   to reduce traffic between the expert kernel and the combine. Flash-Next's model layer reused `WIDE_ROWS`
   for that precision choice. [Pair-precision commit](https://github.com/prestonlogan/hibana/commit/496f18ed7fd4feaa45ce707db55329fe743c4a9f)
3. Recipe patch 0012 then reused `WIDE_ROWS` for shared-expert overlap. The overlapped branch uses FP32 pairs.
   The other branch passes `pairs_bf16=(rows >= WIDE_ROWS)`.
   [Overlap commit](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/commit/c2d7403)
4. Recipe commit `0766d96`, the only edit to patch 0023 on the v1.5 base, changes one line in the kernel
   wrapper. It reports 561-token TTFT dropping from 291.0 to 274.0 ms with no decode effect at up to 64 rows.
   At 256–1023 rows the model also stops using the overlap path and rounds individual pairs to BF16 before
   reduction. The commit and T45/T48 ledger entries attribute the experiment to the wider kernel schedule.
   [Patch 0023 commit](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/commit/0766d96c7d2fca6effcf58d88806aa3bc9837d63) · [T45 and T48](../bench/v15-speed/STATUS.md)

The diagnosis measured bit-identical results when changing only the W3 scheduling threshold with `pairs=False`.
At 300 rows, switching the pair output precision changed 7,679,879 of 7,680,000 values. Restoring the model
layer's two cutoffs to 1024 with the kernel still at 256 reproduced the patch-0022 score and warning set,
including the removal of TC-49 and TC-92 and the return of TC-48. These are prior Spark results.
[Diagnosis and controls](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/40#issuecomment-7367384988)

The port of Hibana draft #7 keeps the scheduling cutoff at 256 and offers 1024 for model-level pair precision
and overlap. The owner decision is whether to adopt 1024 after the paired full-suite and performance retest.
The history cannot show whether the author noticed the side effect, and the remaining share of the TTFT
gain after restoring the model cutoff has not been measured here.
[Optional build](../patches/variants/README.md#40-pair-precision-and-dispatch)
