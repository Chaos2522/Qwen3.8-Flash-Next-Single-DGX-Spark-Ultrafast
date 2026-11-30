# NVIDIA forum follow-ups

**2026-11-29, 11:06 PM Eastern.** The 1 MP trial finished all 153 requests with zero errors. The gateway restored stock v7 and returned text. The 4 MP trial uses the same image, pages, and request settings.

[Forum post #39](https://forums.developer.nvidia.com/t/389731/39) · [Trial ledger](ledger.tsv) · [Receipts](receipts/)

## When to stop a trial

| Task | Kill rule |
|---|---|
| Vision cap | Stop the container below 12 GiB available memory. Keep the 1 MP default if any request fails, any page takes 10 seconds or more, or the accuracy gain fails to exceed repeat spread. Record the text decode control at both caps. |
| Throughput | After the three matched v1.0.0 and v1.2.0 runs, stop if the hard-mode gap is under four points and the Slovak gap is under 3%. Otherwise bisect by release and single change. Drop a fix that moves fast-profile speed by more than 2%. |
| Sampling defaults | Drop a change that alters omitted/unset behavior or explicit sampling values, or that crashes on the no-temperature retry. |
| Repetition guard | Drop defaults that cut either copy workload, miss the real three-token or 30-token loops, stop inside a tool call, or move fast-profile speed by more than 1%. |
| Kernel locks | Stop if lock ownership cannot be proved safely. Keep the change only if an interrupted first compile recovers on restart, logs the extension and preserves live locks. Test with a separate cache under the lab folder. |

The 20-hour window for this forum study starts at 10:49 PM Eastern on 2026-11-29. Every Spark trial stops below 12 GiB available memory. Restore stock v7 and verify a gateway text reply after each lab run.

## Vision resolution

PTom08 reported 46% versus 57% field accuracy at 1 MP and 4 MP on their own scanned documents. The local comparison uses one image build at both settings, 40 held-out CORD v2 receipts, and ten rendered A4 pages at 200 DPI with 6–8 pt text. Each setting gets three temperature-zero passes. Raw receipt images, annotations, and model transcriptions stay on Spark.

The NAVER CLOVA [CORD v2 test split](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data) uses [CC BY 4.0](https://huggingface.co/datasets/naver-clova-ix/cord-v2/blob/7f0115a4b758a71d6473b8d085751692da2fef98/README.md). The pinned test parquet downloaded with SHA-256 `51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7`.

The frozen sample uses 20 receipts above 1 MiPx and 20 at or below it. The selection uses a fixed seed and scalar ground truth for total, subtotal and tax. Repeated amount values in the annotations have no single exact-match answer. The [input IDs and hashes](receipts/ocr-input-identities.json) identify both corpora without distributing images or annotations.

Compare exact field match, per-page prefill, available system memory, and 512-token text decode. Change the default only if the accuracy gain exceeds the repeat spread, all pages stay under ten seconds, and every run completes above the 12 GiB memory floor.

At 1 MP, all three repeats matched 63/76 labeled receipt fields and 48/50 A4 fields. Working-set peak was 94.57 GiB in the CUDA allocator and minimum host memory available was 15,558,100 KiB. The longest page request took 1.53 seconds. The three 512-token English decode rates were 96.19, 100.51 and 100.34 tok/s. The [per-request receipt](receipts/vision-1mp/requests.jsonl) holds engine-reported prefill separately from time to first token, which includes image processing.

The first restore attempt used Compose start and hit a stale Docker network. The existing gateway launcher restored the same v7 service and [returned text](receipts/vision-1mp/restoration.json). Subsequent trials restore through the gateway launcher.

## Throughput regression

Compare the v1.0.0 and v1.2.0 releases at `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`. Use the full and hard-mode tool-eval-bench v3.1 suites with thinking off, seed 42, and three trials. Compare temperature-zero 512-token English and ten Slovak decode prompts, with three repeats per prompt. Use matched settings to isolate any reproduced regression.

## Server temperature default

Add `DEFAULT_TEMPERATURE` and `DEFAULT_TOP_P` for omitted fields on the OpenAI and Anthropic endpoints. Preserve the existing temperature of 1.0 and top-p behavior when unset. Check explicit overrides, including temperature zero, and retry the no-temperature request that crashed v1.1.0.

## Repetition guard

Reproduce the long tool-result link and six-line path cases before changing the visible-text thresholds. Compare with the initial 8/12/0.30 settings, separate natural stops from guard stops, and screen for actual repeat cycles and tool-call completion. [Issue #18](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/18)

## Stale kernel locks

Interrupt a real extension compile in a separate kernel cache, then repeat startup and record the log and recovered request. Verify that a competing live compile keeps its lock. [Issue #19](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/19)
