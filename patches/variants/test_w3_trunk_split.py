"""Check the single W3 tuning entry against the original fallback on CPU."""
from hibana.engine import config
from hibana.kernels import w3

for value in ({}, {"HIBANA_W3_FLASHNEXT_TRUNK_SPLIT": ""}, {"HIBANA_W3_FLASHNEXT_TRUNK_SPLIT": "1"}):
    with config.using(config.EngineConfig.from_env(value)):
        assert w3.splits_for(13312, 2560, 16) == 4
with config.using(config.EngineConfig.from_env({"HIBANA_W3_FLASHNEXT_TRUNK_SPLIT": "0"})):
    assert w3.splits_for(13312, 2560, 16) == 2
    assert w3.splits_for(13312, 2560, 1) == 2
    assert w3.splits_for(13312, 2560, 17) == 1
    assert w3.splits_for(5120, 17408, 16) == 8

print("W3 trunk split variant: ok")
