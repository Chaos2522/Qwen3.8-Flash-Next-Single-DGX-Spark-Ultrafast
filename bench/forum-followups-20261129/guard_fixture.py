"""Replay token rounds against the actual guard implementation."""
import argparse
import json
import runpy
from pathlib import Path
from types import SimpleNamespace


def replay(path):
    guard = runpy.run_path(str(path))
    apply_guard = guard["apply_think_guard"]
    tool_open, tool_close, stop = (guard[key] for key in ("_TOOL_OPEN_ID", "_TOOL_CLOSE_ID", "_EOS_ID"))

    def stream(ids, initial=()):
        params = SimpleNamespace(max_new_tokens=4096, stop_token_ids=(stop,), ignore_eos=False)
        req = SimpleNamespace(prompt_ids=[], output_ids=list(initial), params=params)
        first_change = None
        for start in range(0, len(ids), 8):
            emitted = ids[start:start + 8]
            revised = apply_guard(req, emitted, enabled_override=True)
            req.output_ids.extend(revised)
            if revised != emitted:
                first_change = {"out_tokens": len(req.output_ids), "token": revised[-1]}
                break
        return req, first_change

    cases = {}
    for period in (3, 30):
        _, change = stream(list(range(1000, 1000 + period)) * 80)
        if change is None or change["token"] != stop or change["out_tokens"] >= 512:
            raise AssertionError(f"period-{period} loop was not stopped early")
        cases[f"period_{period}"] = change

    repeated_arguments = list(range(1000, 1030)) * 80
    for label, initial, rest in (
        ("open_from_prefill", (tool_open,), [*repeated_arguments, tool_close]),
        ("open_in_speculative_round", (), [760, tool_open, *repeated_arguments, tool_close]),
    ):
        request, change = stream(rest, initial)
        if change is not None or request.output_ids != [*initial, *rest]:
            raise AssertionError(f"guard changed a tool call: {label}")
        cases[label] = {"tokens_preserved": len(request.output_ids)}
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("think_guard_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.think_guard_path), indent=2))
