"""Run draft Hibana #7's row-boundary check with stubbed kernels on CPU."""
import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hibana.engine import config
from hibana.kernels import w3_moe
from hibana.model.flashnext import moe


for env, expected in (({}, [False, False, False, False, True]),
                      ({"HIBANA_MOE_PAIR_BF16_ROWS": ""}, [False, False, False, False, True]),
                      ({"HIBANA_MOE_PAIR_BF16_ROWS": "256"}, [False, True, True, True, True])):
    choices, overlaps = [], []

    def record_pairs(experts, x, ids, weights, *, pairs, pairs_bf16):
        assert pairs
        choices.append(pairs_bf16)
        return x

    def record_overlap(_stream):
        overlaps.append(True)
        return contextlib.nullcontext()

    fused = SimpleNamespace(ACT_SILU_MUL=0, moe_combine=None, moe_combine_pairs=lambda pairs, *_: pairs)
    weights = SimpleNamespace(get=lambda name: torch.zeros(4, 4, dtype=torch.bfloat16))
    target = SimpleNamespace(num_experts=4, experts_per_token=2, hidden_size=4, moe_intermediate_size=8,
                             shared_expert_intermediate_size=8)
    linear = SimpleNamespace(load=lambda *args: lambda x, **kwargs: x)
    stream = SimpleNamespace(wait_stream=lambda _: None)
    with config.using(config.EngineConfig.from_env(env)):
        layer = moe.MoeLayer(weights, "mlp", torch.device("cpu"), target, linear, "fp8",
                             w3=SimpleNamespace(base=0, experts=4))
    layer.route = lambda x, ctx: (torch.zeros(x.shape[0], 2, dtype=torch.int32), torch.ones(x.shape[0], 2))
    with patch.dict(sys.modules, {"hibana.kernels.flashnext_fused": fused}), \
         patch.object(w3_moe, "w3_moe", record_pairs), \
         patch.object(moe, "_get_shared_stream", return_value=stream), \
         patch.object(torch.cuda, "current_stream", return_value=stream), \
         patch.object(torch.cuda, "stream", side_effect=record_overlap):
        for rows in (255, 256, 300, 1023, 1024):
            x = SimpleNamespace(shape=(rows, 4), device=torch.device("cpu"), is_cuda=True)
            x.contiguous = lambda: x
            layer(x, None)
    assert choices == expected
    assert len(overlaps) == expected.count(False)
    assert w3_moe.WIDE_ROWS == 256

print("0032-moe-pair-rounding: ok")
