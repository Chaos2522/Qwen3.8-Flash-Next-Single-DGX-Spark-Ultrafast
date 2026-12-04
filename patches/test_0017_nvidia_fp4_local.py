"""CPU regression test for 0017-nvidia-fp4-local.patch, run in the image build.

Covers the CPU-testable surface of the FP4-Local loader without requiring a GPU:
- HIBANA_FLASHNEXT_MODEL_ID / REVISION / CACHE_KEY overrides (and RadixArk defaults when unset)
- NVFP4-CSF exception packing and per-slab offset table invariants
- Exact MXFP8 UE8M0 dequantization and auto-detecting BF16 vs MXFP8 helper
- Nested safetensors shard discovery (tensors/model-*.safetensors) in spec_budget.tensor_bytes
- CSF expert auto-detection and expert tensor name lists
"""

from __future__ import annotations

import importlib
import json
import os
import struct
import tempfile
from pathlib import Path

import torch

# 1. Checkpoint config env overrides + unchanged defaults
old_env = {k: os.environ.get(k) for k in (
    "HIBANA_FLASHNEXT_MODEL_ID", "HIBANA_FLASHNEXT_MODEL_REVISION", "HIBANA_FLASHNEXT_CACHE_KEY",
)}
try:
    for k in old_env:
        os.environ.pop(k, None)
    import hibana.model.flashnext.config as fn_cfg
    fn_cfg = importlib.reload(fn_cfg)
    assert fn_cfg.MODEL_ID == "RadixArk/Qwen3.8-Flash-Next-NVFP4", fn_cfg.MODEL_ID
    assert fn_cfg.MODEL_REVISION == "7b719225242aacd3dbd3f9407468c2ee9a9d2594", fn_cfg.MODEL_REVISION
    assert fn_cfg.MODEL_CACHE_KEY == "models--RadixArk--Qwen3.8-Flash-Next-NVFP4", fn_cfg.MODEL_CACHE_KEY

    os.environ["HIBANA_FLASHNEXT_MODEL_ID"] = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
    os.environ["HIBANA_FLASHNEXT_MODEL_REVISION"] = "b9ce18a6887e18c089fdea8509a33e63429a3300"
    fn_cfg = importlib.reload(fn_cfg)
    assert fn_cfg.MODEL_ID == "nvidia/Qwen3.8-Flash-Next-FP4-Local", fn_cfg.MODEL_ID
    assert fn_cfg.MODEL_REVISION == "b9ce18a6887e18c089fdea8509a33e63429a3300", fn_cfg.MODEL_REVISION
    assert fn_cfg.MODEL_CACHE_KEY == "models--nvidia--Qwen3.8-Flash-Next-FP4-Local", fn_cfg.MODEL_CACHE_KEY
finally:
    for k, v in old_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    importlib.reload(fn_cfg)

# 2. CSF exception packing (sorting, empty experts, multi-slab boundaries)
from hibana.kernels.csf_decode import CsfExpertScales, pack_csf_exceptions

r, c = 256, 40  # 2 slabs of 128 * 40 = 5120 elements
e0 = torch.tensor([(0x42 << 24) | 5200, (0x11 << 24) | 10], dtype=torch.int64).to(torch.uint32)
e1 = torch.empty((0,), dtype=torch.uint32)
e2 = torch.tensor([(0x7F << 24) | 5119, (0x80 << 24) | 5120], dtype=torch.int64).to(torch.uint32)
flat_exc, slab_off = pack_csf_exceptions([e0, e1, e2], r=r, c=c, device=torch.device("cpu"))
assert slab_off.shape == (3, 3), slab_off.shape
assert slab_off.tolist() == [[0, 1, 2], [2, 2, 2], [2, 3, 4]], slab_off.tolist()
unpacked_pos = (flat_exc.to(torch.int64) & 0xFFFFFF).tolist()
unpacked_val = ((flat_exc.to(torch.int64) >> 24) & 0xFF).tolist()
assert unpacked_pos == [10, 5200, 5119, 5120], unpacked_pos
assert unpacked_val == [0x11, 0x42, 0x7F, 0x80], unpacked_val

csf = CsfExpertScales(
    fixed_13=torch.zeros((3, 16, 16 * 21), dtype=torch.uint8),
    exc_13=flat_exc, slab_off_13=slab_off, r13=r, c13=c,
    fixed_2=torch.zeros((3, 16, 16 * 21), dtype=torch.uint8),
    exc_2=flat_exc, slab_off_2=slab_off, r2=r, c2=c,
)
assert csf.bytes > 0

# 3. MXFP8 exact UE8M0 dequantization + auto-detecting BF16/MXFP8 loader
from hibana.model.flashnext.linear import dequant_mxfp8, load_bf16_or_mxfp8

w_fp8 = torch.ones((2, 64), dtype=torch.float8_e4m3fn)
# UE8M0: 127 -> 2^0 = 1.0, 128 -> 2^1 = 2.0, 126 -> 2^-1 = 0.5, 0 -> 0.0
sc_u8 = torch.tensor([[127, 128], [126, 0]], dtype=torch.uint8)
dq = dequant_mxfp8(w_fp8, sc_u8)
assert torch.equal(dq[0, :32], torch.full((32,), 1.0))
assert torch.equal(dq[0, 32:], torch.full((32,), 2.0))
assert torch.equal(dq[1, :32], torch.full((32,), 0.5))
assert torch.equal(dq[1, 32:], torch.zeros(32))


class _FakeWeights(dict):
    def get(self, key: str) -> torch.Tensor:
        return self[key]


fw = _FakeWeights({
    "bf16.weight": torch.full((2, 64), 3.0, dtype=torch.bfloat16),
    "mx.weight": w_fp8,
    "mx.weight_scale": sc_u8,
})
assert torch.equal(load_bf16_or_mxfp8(fw, "bf16.weight", torch.device("cpu")), fw["bf16.weight"])
mx_bf16 = load_bf16_or_mxfp8(fw, "mx.weight", torch.device("cpu"))
assert mx_bf16.dtype == torch.bfloat16 and torch.equal(mx_bf16, dq.to(torch.bfloat16))

# 4. Nested safetensors shard discovery in spec_budget.tensor_bytes
from hibana.cache.spec_budget import tensor_bytes

with tempfile.TemporaryDirectory() as td:
    snap = Path(td)
    nested = snap / "tensors" / "model-00001-of-00001.safetensors"
    nested.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({
        "mtp.layers.0.mlp.weight": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]},
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [16], "data_offsets": [64, 96]},
    }).encode()
    nested.write_bytes(struct.pack("<Q", len(header)) + header + bytes(96))
    (snap / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "mtp.layers.0.mlp.weight": "tensors/model-00001-of-00001.safetensors",
            "model.embed_tokens.weight": "tensors/model-00001-of-00001.safetensors",
        },
    }))
    total, largest = tensor_bytes(snap, prefix="mtp.")
    assert total == 64 and largest == 64, (total, largest)
    all_total, all_largest = tensor_bytes(snap)
    assert all_total == 96 and all_largest == 64, (all_total, all_largest)

# 5. CSF expert detection & module imports
from hibana.model.flashnext.moe import is_csf_experts, nvfp4_expert_names
import hibana.kernels.mxfp8_gemv_cuda  # noqa: F401
import hibana.kernels.nvfp4_w4a16_moe  # noqa: F401
import hibana.kernels.ple_nvfp4  # noqa: F401

assert not is_csf_experts({"p.experts.0.down_proj.weight_scale": None}, "p")
assert is_csf_experts({"p.experts.0.down_proj.weight_scale.nvfp4_csf_fixed": None}, "p")
assert len(nvfp4_expert_names("p", 2, csf=False)) == 2 * 3 * 4
assert len(nvfp4_expert_names("p", 2, csf=True)) == 2 * 3 * 5

# 6. FastSafetensorsReader parallel pread + SnapshotWeights.get() / close(keep_fast=...) lifecycle
from hibana.weights.fast_io import get_fast_reader
from hibana.weights.safetensors import SnapshotWeights
from hibana.model.flashnext.moe import read_nvfp4_csf_experts_cpu, upload_nvfp4_csf_experts  # noqa: F401
from hibana.kernels.mxfp8_gemv_cuda import mxfp8_tc_cuda  # noqa: F401

with tempfile.TemporaryDirectory() as td:
    snap = Path(td)
    shard = snap / "tensors" / "model-00001-of-00001.safetensors"
    shard.parent.mkdir(parents=True, exist_ok=True)
    payload_u8 = bytes(range(64))
    payload_f32 = struct.pack("<f", 3.5)
    bf16_ref = torch.tensor([1.0, -2.5, 0.25, 4.0], dtype=torch.bfloat16)
    payload_bf16 = bf16_ref.view(torch.uint16).numpy().tobytes()
    header = json.dumps({
        "t.u8": {"dtype": "U8", "shape": [8, 8], "data_offsets": [0, 64]},
        "t.f32": {"dtype": "F32", "shape": [], "data_offsets": [64, 68]},
        "t.bf16": {"dtype": "BF16", "shape": [4], "data_offsets": [68, 76]},
    }).encode()
    shard.write_bytes(struct.pack("<Q", len(header)) + header + payload_u8 + payload_f32 + payload_bf16)
    (snap / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "t.u8": "tensors/model-00001-of-00001.safetensors",
            "t.f32": "tensors/model-00001-of-00001.safetensors",
            "t.bf16": "tensors/model-00001-of-00001.safetensors",
        },
    }))
    w = SnapshotWeights(snap)
    fio = get_fast_reader(w)
    dst = torch.empty((8, 8), dtype=torch.uint8)
    fio.read_tensor_into("t.u8", dst.data_ptr(), 64)
    assert dst.reshape(-1).tolist() == list(range(64))
    assert abs(fio.read_scalar_f32("t.f32") - 3.5) < 1e-6
    assert torch.equal(w.get("t.bf16"), bf16_ref)
    assert torch.equal(w.get("t.u8"), dst)
    w.close(keep_fast=True)
    assert getattr(w, "_fast_io", None) is fio
    assert torch.equal(w.get("t.bf16"), bf16_ref)
    w.close()
    assert getattr(w, "_fast_io", None) is None

# 7. Verify portable CUDA arch guards in Blackwell MXFP8 TC & NVFP4 MTP kernels
mxfp8_src = (Path(hibana.kernels.mxfp8_gemv_cuda.__file__).parent / "csrc" / "mxfp8_gemv.cu").read_text()
assert "kind::mxf8f6f4" in mxfp8_src and "__CUDA_ARCH__ >= 1200" in mxfp8_src
mtp_src = (Path(hibana.kernels.nvfp4_w4a16_moe.__file__).parent / "csrc" / "nvfp4_w4a16_moe.cu").read_text()
assert "__nv_cvt_fp4x2_to_halfraw2" in mtp_src and "__CUDA_ARCH__ >= 1000" in mtp_src

print("0017-nvidia-fp4-local: ok")
