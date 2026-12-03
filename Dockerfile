# Hibana at a pinned commit plus this recipe's patches, with its locked GB10 environment (uv.lock: torch 2.13 cu130, FlashInfer 0.6.17, Triton).
# Hibana runs on the host with uv by default; this puts the same `uv sync` in an image. The CUDA 13 devel base gives
# the /usr/local/cuda/bin/nvcc that Hibana's preflight wants and its first-use kernel builds need.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d

COPY --from=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 /uv /usr/local/bin/uv

ARG HIBANA_REPO=https://github.com/sharar-project/hibana.git
ARG HIBANA_COMMIT=d474b74d5a892b2cd1cc8fc50cb17946e2a539bb

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

# A uv-managed Python 3.12 (pyproject: python-preference only-managed), kept in the image, not in a cache volume.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1

WORKDIR /opt/hibana
RUN git init -q . \
    && git remote add origin "$HIBANA_REPO" \
    && git fetch -q --depth 1 origin "$HIBANA_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$HIBANA_COMMIT"
RUN uv sync --frozen
# Patches go on after the sync (the project is installed editable), so a patch change keeps the cached environment.
# 0001: cast tool arguments by anyOf/oneOf and type lists too, so an Optional[list] arrives as a list, not a string.
COPY patches/ /opt/patches/
RUN git apply /opt/patches/0001-tool-args-anyof.patch \
    && grep -q 'def _types(schema: dict)' hibana/api/parsers/tools.py
# 0002: image input for Flash-Next (Qwen vision tower and projector, image placeholders, multimodal M-RoPE positions in
#       attention and the sparse indexer). Upstream Hibana loads images only for Nemotron and Bolt.
# 0003: image requests keep speculative MTP decoding and run the captured CUDA graphs (M-RoPE rotary inputs), instead of
#       plain eager decoding.
RUN git apply /opt/patches/0002-flashnext-vision.patch \
    && git apply /opt/patches/0003-vision-speculation-graphs.patch \
    && grep -q 'class QwenVision' hibana/model/flashnext/vision.py \
    && grep -q 'HIBANA_VISION_GRAPHS' hibana/engine/config.py
# 0004 (v1.1.0, fixed in v1.1.1): repetition guard and late </think> ramp, distilled MTP draft head with 3-bit experts, GB10 kernels
#       (HyperConnection mix, split-K sparse attention, 3-bit GEMM geometry), route renormalization, prefill warmup.
#       The opt-in parts are switched on by compose.yaml; see the patch header.
RUN git apply /opt/patches/0004-v1.1-exact-speed-stack.patch \
    && ! grep -q 'if batch.eager:' hibana/engine/spec.py \
    && grep -q '_tail_periodic' hibana/engine/think_guard.py \
    && grep -q 'HIBANA_MTP_W3_EXPERTS_PATH' hibana/model/flashnext/mtp.py \
    && grep -q '_sparse_gqa_splitk_kernel' hibana/kernels/qsa/attention.py \
    && git apply /opt/patches/0005-qsa-guided-draft-attention.patch \
    && grep -q 'mtp_qsa_guide' hibana/engine/config.py \
    && grep -q 'QSA_GUIDE' hibana/model/flashnext/attention.py \
    && grep -q '_capture_qsa_guide' hibana/proposers/mtp.py \
    && .venv/bin/python -m compileall -q hibana
# 0006: </think> closes thinking only after a newline-ending token, and the parser ends reasoning on the token id.
RUN git apply /opt/patches/0006-think-close-token.patch \
    && grep -q 'think_close' hibana/engine/spec.py \
    && grep -q 'def feed(self, delta: str, marks' hibana/api/parsers/reasoning.py \
    && ! grep -q 'text.find(THINK_END)' hibana/api/parsers/reasoning.py \
    && .venv/bin/python -m compileall -q hibana
# 0007: startup settings fill only omitted request sampling fields.
RUN git apply /opt/patches/0007-request-sampling-defaults.patch \
    && .venv/bin/python -m compileall -q hibana/api
# 0008: tolerate long copied text and keep tool arguments intact.
# 0009: identify builds and reclaim abandoned PyTorch extension locks.
RUN git apply /opt/patches/0008-protect-tool-calls-and-copying.patch \
    && git apply /opt/patches/0009-recover-torch-extension-locks.patch \
    && .venv/bin/python -m compileall -q hibana
# 0010: one JSON log line per HTTP request on stdout, with token counts and timings; HIBANA_LOG_REQUESTS=0 disables it.
RUN git apply /opt/patches/0010-request-logging.patch \
    && grep -q 'class RequestLogMiddleware' hibana/api/server.py \
    && grep -q 'HIBANA_LOG_REQUESTS' hibana/api/server.py \
    && .venv/bin/python /opt/patches/test_0010_request_logging.py \
    && .venv/bin/python -m compileall -q hibana
# 0011: gate sampled soft acceptance by top K within M nats (upstream fa32d14c).
RUN git apply /opt/patches/0011-accept-soft-gate.patch \
    && grep -q 'HIBANA_ACCEPT_SOFT_GATE' hibana/engine/config.py \
    && grep -q 'parse_soft_gate' hibana/api/validation.py \
    && .venv/bin/python -m compileall -q hibana
# 0012: overlap shared MLP on a side CUDA stream concurrently with routed MoE inside CUDA graphs.
RUN git apply /opt/patches/0012-moe-shared-overlap.patch \
    && grep -q 'HIBANA_MOE_OVERLAP' hibana/model/flashnext/moe.py \
    && .venv/bin/python -m compileall -q hibana/model/flashnext/moe.py
# 0013: spell out the QSA scorer FP32 FMA order (upstream 75fba22b, faster on Triton 3.7 and 3.8).
RUN git apply /opt/patches/0013-qsa-scorer-fma.patch \
    && .venv/bin/python -m compileall -q hibana/kernels/qsa/selection.py
# 0014: overlap QKV projection on a side CUDA stream concurrently with QSA indexer replay inside CUDA graphs.
RUN git apply /opt/patches/0014-qsa-qkv-overlap.patch \
    && grep -q 'HIBANA_QSA_QKV_OVERLAP' hibana/model/flashnext/attention.py \
    && .venv/bin/python -m compileall -q hibana/model/flashnext/attention.py
# 0015: draw a rounding rejection's correction from the target (upstream 432311a3, sampled verification quality fix).
RUN git apply /opt/patches/0015-rounding-rejection-fix.patch \
    && .venv/bin/python -m compileall -q hibana/engine/rejection.py hibana/kernels/sampled_verify.py
# 0016: overlap GDN in_z and in_ba projections on a side CUDA stream concurrently with verify_convolve inside CUDA graphs.
RUN git apply /opt/patches/0016-gdn-conv-overlap.patch \
    && grep -q 'HIBANA_GDN_CONV_OVERLAP' hibana/model/flashnext/gdn.py \
    && .venv/bin/python -m compileall -q hibana/model/flashnext/gdn.py
# 0017: pre-packed zero-shuffle coalesced uint4 Tensor-Core HyperConnection.mix (kSplitK=8, 4x N-tiling on up; bit-exact).
RUN git apply /opt/patches/0017-hyper-mix-prepack.patch \
    && grep -q 'hyper_mix_tc_prepack' hibana/kernels/hyper_mix_cuda.py \
    && .venv/bin/python -m compileall -q hibana/kernels/hyper_mix_cuda.py
# 0018: report max_model_len in /v1/models (upstream 21bac242).
RUN git apply /opt/patches/0018-api-max-model-len.patch \
    && grep -q 'max_model_len' hibana/api/server.py \
    && .venv/bin/python -m compileall -q hibana/api/server.py
# 0019: key SSD prefix store by snapshot weight files (upstream 005513af, hibana#14).
RUN git apply /opt/patches/0019-ssd-weight-identity.patch \
    && grep -q 'snapshot_identity' hibana/weights/safetensors.py \
    && grep -q 'weights_identity' hibana/engine/executor.py \
    && .venv/bin/python -m compileall -q hibana/engine/executor.py hibana/target.py hibana/weights/safetensors.py
# 0020: lower hyper_prefill.ROWS from 1024 to 256 (1.84x faster HyperConnection.mix on 256-1023 token prefills).
RUN git apply /opt/patches/0020-hyper-prefill-rows256.patch \
    && grep -q '^ROWS = 256' hibana/kernels/hyper_prefill.py \
    && .venv/bin/python -m compileall -q hibana/kernels/hyper_prefill.py
# 0021: add bit-exact cuBLASLt FP8 tactics for Flash-Next's 36 GDN projections (8192x2560, 4096x2560, 2560x4096) at 2K prefill chunks.
RUN git apply /opt/patches/0021-prefill-gdn-fp8-algos.patch \
    && grep -q '(8192, 2560): 3' hibana/kernels/prefill_gemm.py \
    && .venv/bin/python -m compileall -q hibana/kernels/prefill_gemm.py
# 0022: enable SM120/SM121 CuTe GDN prefill for int8 SSM state pools (3.48x faster GDN prefill, -1.82s off 100K TTFT).
RUN git apply /opt/patches/0022-cute-gdn-prefill-int8.patch \
    && grep -q 'delta_rule_prefill_dsl' hibana/model/gdn.py \
    && .venv/bin/python -m compileall -q hibana/model/gdn.py
# 0023: lower w3_moe.WIDE_ROWS from 1024 to 256 (-17 ms additional 561-token TTFT; -13.9% total vs v1.4.0; zero decode impact).
RUN git apply /opt/patches/0023-w3-moe-wide-rows256.patch \
    && grep -q '^WIDE_ROWS = 256' hibana/kernels/w3_moe.py \
    && .venv/bin/python -m compileall -q hibana/kernels/w3_moe.py

# 0024: reuse the fused QSA page selector in single-request verify graphs.
RUN git apply /opt/patches/0024-qsa-graph-page-selection.patch \
    && grep -q 'fused_topk=fused_topk' hibana/model/flashnext/indexer.py \
    && .venv/bin/python -m compileall -q hibana/kernels/qsa/selection.py hibana/model/flashnext/indexer.py

# 0025: opt-in cadence for an existing stream during prompt prefill.
RUN git apply /opt/patches/0025-smooth-streaming-cadence.patch \
    && grep -q 'smooth_streaming=current().smooth_streaming' hibana/api/server.py \
    && .venv/bin/python -m compileall -q hibana/api/server.py hibana/engine/config.py hibana/engine/scheduler.py

# 0026: one-request W3 verify skips router score work when the guaranteed set fills the budget.
RUN git apply /opt/patches/0026-single-verify-route-budget.patch \
    && grep -q 'def _budget_select_single_kernel' hibana/kernels/flashnext_fused.py \
    && .venv/bin/python -m compileall -q hibana/kernels/flashnext_fused.py

# 0027: score and rank only visible groups in the single-request verify graph.
RUN git apply /opt/patches/0027-qsa-visible-prefix.patch \
    && grep -q 'topk_pages_visible' hibana/kernels/qsa/csrc/score_exact.cu \
    && .venv/bin/python -m compileall -q hibana/kernels/qsa/selection.py

# 0028: do not read stale partial outputs from empty sparse attention splits.
RUN git apply /opt/patches/0028-qsa-empty-split-merge.patch \
    && grep -q 'mask=lse !=' hibana/kernels/qsa/attention.py \
    && .venv/bin/python -m compileall -q hibana/kernels/qsa/attention.py

# 0029: reset quote state at newlines and cover the target vocabulary (tedinoue, issue #30).
RUN git apply /opt/patches/0029-think-close-line-state.patch \
    && .venv/bin/python /opt/patches/test_0029_think_close.py

# 0030: keep structured copies intact and expose visible repetition stops.
RUN git apply /opt/patches/0030-think-guard-replays.patch

# 0031: enforce explicit reasoning budgets and reject invalid values.
RUN git apply /opt/patches/0031-reject-thinking-budget.patch \
    && .venv/bin/python /opt/patches/test_0031_thinking_budget.py

# 0032: restore the Flash-Next model's 1024-row pair precision and overlap cutoff.
RUN git apply /opt/patches/0032-moe-pair-rounding.patch \
    && .venv/bin/python /opt/patches/test_0032_moe_pair_rounding.py

# 0033: discount separated prompt echoes while keeping contiguous loops eligible.
RUN git apply /opt/patches/0033-think-prompt-echoes.patch \
    && .venv/bin/python /opt/patches/test_0030_think_guard.py

# 0034: clamp explicit reasoning budgets to the effective total output cap.
RUN git apply /opt/patches/0034-clamp-reasoning-budget.patch \
    && .venv/bin/python -m compileall -q hibana/api/server.py

# 0035: optionally omit generated reasoning from both structured APIs.
RUN git apply /opt/patches/0035-omit-structured-reasoning.patch \
    && .venv/bin/python -m compileall -q hibana/api/server.py

ARG V15_W3_SPLIT_VARIANT=0
ARG V15_FORCED_TOOL_BUDGET_VARIANT=0
RUN if [ "$V15_W3_SPLIT_VARIANT" = 1 ]; then \
        git apply /opt/patches/variants/w3-trunk-split-toggle.patch && \
        .venv/bin/python /opt/patches/variants/test_w3_trunk_split.py; \
    fi
RUN if [ "$V15_FORCED_TOOL_BUDGET_VARIANT" = 1 ]; then \
        git apply /opt/patches/variants/forced-tool-thinking-budget.patch && \
        .venv/bin/python /opt/patches/variants/test_forced_tool_thinking_budget.py; \
    fi

ENV PATH=/opt/hibana/.venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TRITON_CACHE_DIR=/root/.cache/triton
# No GPU at build time: the launcher is torch-free, so check that it and the locked torch build are there.
RUN hibana --help >/dev/null \
    && python /opt/patches/test_0001_tool_args_anyof.py \
    && python -c "import importlib.metadata as m; v = m.version('torch'); assert v.startswith('2.13.0') and 'cu130' in v, v; print('torch', v)"
