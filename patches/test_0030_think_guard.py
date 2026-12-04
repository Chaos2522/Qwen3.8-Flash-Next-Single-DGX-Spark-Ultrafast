"""CPU replays of the v1.5 guard regressions through actual emitted-token handling."""
import os
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

from hibana.api.messages import stop_reason
from hibana.engine import think_guard as guard
from hibana.engine import request
from guard_replay import detector, replay


# #34: seven shared stems fit in the detector's window. Each distinct path survives, including at
# single-token granularity. The punctuation-plus-newline ID comes from the tokenizer vocabulary.
stem = list(range(1000, 1025))
newline = 699
guard.install_newline_ids({"Ċ": 198, "ĊĊ": 271, ".Ċ": newline})
rows = [stem + [2000 + item, newline] for item in range(50)]
copies = [token for row in rows for token in row]
# Draft Hibana #4: even two consecutive newline tokens are safe if the complete
# repeated span occurs in the input. A loop of the first line still stops.
draft_rows = [list(range(100, 128)) + [400 + item, 198, 271] for item in range(50)]
draft_copy = [token for row in draft_rows for token in row]
for flag, expected in ((None, "stop"), ("0", "stop"), ("1", "repetition")):
    with patch.dict(os.environ):
        os.environ.pop("HIBANA_REPORT_REPETITION_STOP", None)
        if flag is not None:
            os.environ["HIBANA_REPORT_REPETITION_STOP"] = flag
        request_type = run_path(request.__file__)["Request"]
    for chunk in (1, 2, 4, 8):
        req = replay(vars(guard), copies + [guard._EOS_ID], chunk=chunk, request_type=request_type)
        assert req.output_ids == copies + [guard._EOS_ID], (chunk, len(req.output_ids))
        assert req.finish_reason == "stop"
        req = replay(vars(guard), rows[0] * 50, chunk=chunk, request_type=request_type)
        assert req.finish_reason == expected and len(req.output_ids) < 300
        assert req.output_ids[-1] == guard._EOS_ID
        req = replay(vars(guard), draft_copy + [guard._EOS_ID], [9, *draft_copy, 8],
                     chunk=chunk, request_type=request_type)
        assert req.output_ids == draft_copy + [guard._EOS_ID] and req.finish_reason == "stop"
        req = replay(vars(guard), draft_rows[0] * 50, draft_copy, chunk=chunk, request_type=request_type)
        assert req.finish_reason == expected

assert stop_reason("repetition", None) == ("repetition", None)
assert replay(vars(guard), copies, limit=51, chunk=1).finish_reason == "length"

# #43: the long low-novelty check stays quiet before 512 tokens, and the same repeating numeric
# schedule stays quiet later when the matched span is copied from the input. It still trips on a loop.
cycle = list(range(1100, 1143))
schedule = cycle * 16
thinking = [guard._OPEN_ID]
assert replay(detector("LONG_LOWNOV"), schedule[:500], thinking).output_ids == schedule[:500]
assert replay(detector("LONG_LOWNOV"), schedule, schedule + thinking).output_ids == schedule
assert replay(vars(guard), schedule, schedule + thinking).output_ids == schedule
assert replay(vars(guard), cycle * 24, schedule + thinking).output_ids[-1] == guard._CLOSE_ID
assert replay(detector("LONG_LOWNOV"), schedule, thinking).output_ids[-1] == guard._CLOSE_ID
assert replay(detector("LONG_LOWNOV", HIBANA_TG_LONG_THINK_MIN_TOKENS="0"),
              schedule[:250], thinking).output_ids[-1] == guard._CLOSE_ID

# Prompt echoes separated by changing reasoning must not accumulate toward either long threshold.
# The extra prefix moves the entire replay beyond the minimum reasoning length.
quote = list(range(1000, 1036))
echoes = list(range(3000, 4550)) + [
    token for i in range(6) for token in [6000 + i, *quote, 7000 + i]
]
for family in ("LONG_HARD", "LONG_LOWNOV"):
    for chunk in (1, 4, 8):
        module = detector(family)
        assert replay(module, echoes, thinking, limit=4096, chunk=chunk).output_ids[-1] == guard._CLOSE_ID
        assert replay(module, echoes, quote + thinking, limit=4096, chunk=chunk).output_ids == echoes

# The real tokenizer merges a quote's first and last tokens with the text around it
# (".\nThink", "print?\n"), so the repeated n-grams at the quote edges are not exact
# prompt copies. Up to HIBANA_TG_PROMPT_EDGE_TOKENS trimmed edge tokens still match.
merged = list(range(3000, 4550)) + [
    token for i in range(6) for token in [6000 + i, 8000, *quote[1:-1], 8001, 7000 + i]
]
for family in ("LONG_HARD", "LONG_LOWNOV"):
    for chunk in (1, 4, 8):
        assert replay(detector(family), merged, quote + thinking, limit=4096, chunk=chunk).output_ids == merged
        strict = detector(family, HIBANA_TG_PROMPT_EDGE_TOKENS="0")
        assert replay(strict, merged, quote + thinking, limit=4096, chunk=chunk).output_ids[-1] == guard._CLOSE_ID

# #33: a longer requested generation has more tolerance, while an ongoing loop still closes thinking.
low = replay(detector("LONG_LOWNOV"), cycle * 30, thinking, limit=8192)
high = replay(detector("LONG_LOWNOV"), cycle * 30, thinking, limit=24576)
assert 512 <= len(low.output_ids) < 1024 <= len(high.output_ids) < 1300
assert low.output_ids[-1] == high.output_ids[-1] == guard._CLOSE_ID
assert not low.finished and not high.finished

# #43: enabling only one family can surface that detector; disabling it still leaves the guard running.
for name, mode, tokens, label in (
    ("LONG_HARD", "think", cycle * 20, "long_n"),
    ("LONG_LOWNOV", "think", cycle * 20, "long_lownov_"),
    ("SHORT_HARD", "prose", list(range(20)) * 20, "short_hard_"),
    ("SHORT_LOWNOV", "prose", list(range(20)) * 20, "short_lownov_"),
    ("PERIODIC", "prose", list(range(3)) * 80, "periodic_"),
    ("CODE_LONG", "code", list(range(7)) * 80, "code_long_"),
    ("CODE_PERIODIC", "code", list(range(7)) * 80, "code_periodic_"),
):
    assert detector(name)["_PhaseWindow"]().push_and_check(tokens, mode).startswith(label)
    assert detector()["_PhaseWindow"]().push_and_check(tokens, mode) is None

unique = list(range(1000, 1200))
assert replay(detector("BUDGET"), unique, thinking, limit=150).output_ids[-1] == guard._CLOSE_ID
assert replay(detector(), unique, thinking, limit=150).finish_reason == "length"
before_eos = unique[:72] + [guard._EOS_ID]
assert replay(detector("PREMATURE_EOS"), before_eos, thinking).output_ids[-1] == guard._CLOSE_ID
assert replay(detector(), before_eos, thinking).finish_reason == "stop"

for enabled in ("0", "1"):
    module = detector("PREMATURE_EOS", HIBANA_TG_POST_CLOSE_EOS_ENABLED=enabled)
    req = replay(module, before_eos, thinking, chunk=1)
    eos = module["apply_think_guard"](req, [guard._EOS_ID], enabled_override=True)
    assert eos == [guard._NL2_ID if enabled == "1" else guard._EOS_ID]

# Reuse the earlier replay helper, including its in-flight tool-call controls, when run from the recipe.
fixture = Path(__file__).resolve().parents[1] / "bench/forum-followups-20261129/guard_fixture.py"
if fixture.is_file():
    sys.path.insert(0, str(fixture.parent))
    from copy_guard_trial import copy_cases

    assert len(run_path(str(fixture))["replay"](Path(guard.__file__))) == 4
    _, slide_lines, _ = copy_cases()["slides"]
    # Use deterministic IDs for the shared URL stem, changing slide number, and newline.
    slide_ids = []
    for index, line in enumerate(slide_lines):
        assert "/images/slide" in line and line.endswith("-1.png)")
        slide_ids.extend([4000 + index, *stem, 5000 + index, 198])
    assert replay(vars(guard), slide_ids, chunk=8).output_ids == slide_ids

print("0030-think-guard: ok")
