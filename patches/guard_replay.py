"""Replay guard rewrites through the emitted-token request path on CPU."""

import os
from runpy import run_path
from unittest.mock import patch

from hibana.engine import think_guard as guard
from hibana.engine.request import Request
from hibana.engine.sampler import SamplingParams


def replay(module, ids, prompt=(), limit=8192, chunk=4, request_type=Request):
    req = request_type(list(prompt), SamplingParams(max_new_tokens=limit, stop_token_ids=(guard._EOS_ID,)))
    for start in range(0, len(ids), chunk):
        emitted = ids[start:start + chunk]
        for token in module["apply_think_guard"](req, emitted, enabled_override=True):
            req.push(token)
        if req.finished or req.output_ids[-len(emitted):] != emitted:
            break
    return req


families = ("LONG_HARD", "LONG_LOWNOV", "SHORT_HARD", "SHORT_LOWNOV", "PERIODIC",
            "CODE_LONG", "CODE_PERIODIC", "BUDGET", "PREMATURE_EOS", "POST_CLOSE_EOS")


def detector(name=None, **settings):
    env = {f"HIBANA_TG_{family}_ENABLED": str(int(family == name)) for family in families}
    with patch.dict(os.environ, {**env, **settings, "HIBANA_THINK_GUARD_LOG": "0"}):
        return run_path(guard.__file__)
