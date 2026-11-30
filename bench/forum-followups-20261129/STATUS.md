# NVIDIA forum follow-ups

**2026-11-29, 10:53 PM Eastern.** Stock v7 returned text through the gateway. The recipe now accepts a vision pixel limit, reserves workspace for that limit, and separates image cache entries by limit. The default stays at 1 MP while the two settings are tested.

[Forum post #39](https://forums.developer.nvidia.com/t/389731/39) · [Trial ledger](ledger.tsv) · [Receipts](receipts/)

## Vision resolution

PTom08 reported 46% versus 57% field accuracy at 1 MP and 4 MP on their own scanned documents. The local comparison uses one image build at both settings, 40 held-out CORD v2 receipts, and ten rendered A4 pages at 200 DPI with 6–8 pt text. Each setting gets three temperature-zero passes. Raw receipt images, annotations, and model transcriptions stay on Spark.

The NAVER CLOVA [CORD v2 test split](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data) uses [CC BY 4.0](https://huggingface.co/datasets/naver-clova-ix/cord-v2/blob/7f0115a4b758a71d6473b8d085751692da2fef98/README.md). The pinned test parquet downloaded with SHA-256 `51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7`.

Compare exact field match, per-page prefill, available system memory, and 512-token text decode. Change the default only if the accuracy gain exceeds the repeat spread, all pages stay under ten seconds, and every run completes above the 12 GiB memory floor.

## Throughput regression

Compare the v1.0.0 and v1.2.0 releases at `PROFILE=throughput PARALLEL=8 DRAFT_VOCAB=0`. Use the full and hard-mode tool-eval-bench v3.1 suites with thinking off, seed 42, and three trials. Compare temperature-zero 512-token English and ten Slovak decode prompts, with three repeats per prompt. Use matched settings to isolate any reproduced regression.

## Server temperature default

Measure omitted and explicit temperature on both the OpenAI and Anthropic endpoints. Keep the current omitted default of 1.0 unless configured and preserve explicit per-request values, including zero.
