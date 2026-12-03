"""GPU follow-up cases for the v1.5 recipe, with raw data and scored JSON receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

from spark_runner import Kit, MemoryFloor, ServerCleanupError, handle_termination, server, volume_args


RECIPE = Path(__file__).resolve().parents[2]
TOOL_VERSION = "3.1.1.dev4+ga53ff61de"
EXPECTED = {"24": "45–120 minutes", "33": "60–150 minutes", "40": "60–150 minutes"}
TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(properties)},
    }}
    for name, description, properties in (
        ("lookup_batch", "Retrieve the approved counts for one batch.", {"batch": {"type": "string"}}),
        ("submit_total", "Record the total for one batch.", {"batch": {"type": "string"}, "total": {"type": "integer"}}),
    )
]


def chat(kit, messages, max_tokens, **options):
    start = time.monotonic()
    body = {"model": "local-ai", "messages": messages, "max_tokens": max_tokens, **options}
    data = kit.http_json("/v1/chat/completions", body, timeout=1800)
    if kit.dry:
        return {}, {"duration_seconds": 0}
    choice = data["choices"][0]
    return choice["message"], {"duration_seconds": round(time.monotonic() - start, 2),
                               "usage": data["usage"], "finish_reason": choice["finish_reason"]}


def repeated_words(text):
    words = re.findall(r"\S+", text.lower())
    seen = {}
    for start in range(len(words) - 19):
        span = tuple(words[start:start + 20])
        first = seen.setdefault(span, start)
        if start - first >= 20:
            return {"first_word": first, "repeat_word": start}
    return None


def long_output(kit, volumes):
    workloads = (
        ("long-list", "Write exactly 300 distinct, numbered release-checklist steps for relocating a community library. "
         "Include useful details and use one line per step. Number the lines 1 through 300.", 18000, True),
        ("long-essay", "Write a 20,000-word essay about restoring and operating a small island railway. Use concrete "
         "engineering, staffing, and budget examples. Start the essay immediately and keep sections distinct.", 49152, False),
    )
    for profile in ("fast", "exact"):
        kit.args.profile = profile
        with server(kit, kit.args.image, profile, volumes(profile)):
            for name, prompt, limit, thinking in workloads:
                for repeat in range(1, 6):
                    options = {"seed": 20261202 + repeat} if thinking else {"temperature": 0, "top_p": 1}
                    message, stats = chat(kit, [{"role": "user", "content": prompt}], limit,
                                          chat_template_kwargs={"enable_thinking": thinking}, **options)
                    visible = message.get("content") or ""
                    reasoning = message.get("reasoning_content") or ""
                    numbers = [int(x) for x in re.findall(r"(?m)^\s*(\d+)[.)]\s+", visible)]
                    yield {"profile": profile, "case": name, "trial": repeat, "request_max_tokens": limit,
                           "thinking": thinking, **options, **stats, "visible_words": len(visible.split()),
                           "ordered_300_lines": numbers == list(range(1, 301)) if thinking else None,
                           "visible_repeat": repeated_words(visible), "reasoning_repeat": repeated_words(reasoning),
                           "message": message}


def agent_task(kit, effort, repeat, index):
    batch = f"LAB-{index:02d}"
    counts = [index + 2, index * 2 + 5, index * 3 + 7]
    expected = sum(counts)
    # Background records give six workloads different input lengths. Keep the exact
    # prompt identical across efforts and record the server's measured token count.
    background = "\n".join(
        f"Archive {i:05d} | dock {i % 31} | pallet {i % 97} | audit complete"
        for i in range(2000 + index * 1300)
    )
    messages = [{"role": "user", "content": (
        f"{background}\n\nThese archive rows are unrelated. Call lookup_batch for {batch}, "
        "sum its approved counts, then call submit_total for that batch with the sum. "
        "After the tool confirms the write, reply with the integer only."
    )}]
    steps, looked_up, submitted = [], False, False
    for _ in range(4):
        message, stats = chat(kit, messages, 8192, tools=TOOLS, reasoning_effort=effort,
                              chat_template_kwargs={"enable_thinking": True})
        steps.append({"message": message, **stats})
        calls = message.get("tool_calls") or []
        if not calls:
            break
        messages.append({k: message[k] for k in ("content", "tool_calls", "reasoning_content") if k in message}
                        | {"role": "assistant"})
        for call in calls:
            function = call["function"]
            try:
                values = json.loads(function["arguments"])
            except (ValueError, TypeError):
                values = None
            outcome = {"error": "invalid tool call or order"}
            if function["name"] == "lookup_batch" and values == {"batch": batch}:
                looked_up = True
                outcome = {"approved_counts": counts}
            elif (function["name"] == "submit_total" and looked_up and not submitted
                  and values == {"batch": batch, "total": expected}):
                submitted = True
                outcome = {"recorded": expected}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(outcome)})
    final = (steps[-1]["message"].get("content") or "").strip()
    return {"effort": effort, "trial": repeat, "case": batch, "expected_total": expected,
            "lookup_ok": looked_up, "write_ok": submitted, "pass": submitted and final == str(expected),
            "turns": steps}


def agent_effort(kit, volumes):
    with server(kit, kit.args.image, "fast", volumes("fast"), extra_env={"PARALLEL": "3"}):
        with ThreadPoolExecutor(max_workers=3) as pool:
            for repeat in range(1, kit.args.repeats + 1):
                for effort in ("low", "medium", "xhigh"):
                    futures = [pool.submit(agent_task, kit, effort, repeat, index) for index in range(1, 7)]
                    for future in futures:
                        yield future.result()


def sample_ttft(kit, container):
    text = ("Describe the maintenance plan for a coastal railway, including rolling stock, bridges, "
            "signals, drainage, station access, and crew training. " * 60)
    tokens = kit.http_json("/tokenize", {"text": text})["tokens"][:561]
    if len(tokens) != 561:
        raise ValueError("TTFT input did not reach exactly 561 tokens")
    kit.run("curl", "-fsS", "-X", "POST", f"http://127.0.0.1:{kit.args.port}/flush_cache")
    started = datetime.now(timezone.utc).isoformat()
    reply = kit.http_json("/v1/completions", {"prompt": tokens, "max_tokens": 1, "temperature": 0})
    if reply["usage"]["prompt_tokens"] != 561 or reply["usage"]["completion_tokens"] != 1:
        raise ValueError("TTFT request did not use 561 input tokens and one output token")
    for _ in range(5):
        logs = kit.run("docker", "logs", "--since", started, container, timeout=10)
        entries = [json.loads(line) for line in logs.splitlines() if line.startswith("{")]
        for entry in entries:
            if (entry.get("path"), entry.get("prompt_tokens"), entry.get("completion_tokens")) == (
                    "/v1/completions", 561, 1):
                if entry["cached_tokens"] != 0:
                    raise ValueError("expected an uncached 561-token prompt")
                return {"case": "ttft-561", "ttft_ms": entry["ttft_ms"], "prompt_tokens": 561,
                        "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                        "request_id": entry["rid"], "cached_tokens": 0}
        time.sleep(0.2)
    raise ValueError("server did not log the 561-token TTFT request")


def tool_quality(kit, volumes):
    version = kit.run(kit.args.tool_eval, "--version")
    if not kit.dry and TOOL_VERSION not in version:
        raise ValueError(f"expected tool-eval-bench {TOOL_VERSION}, got {version}")
    extra_env = {}
    if kit.args.moe_pair_rows is not None:
        extra_env["HIBANA_MOE_PAIR_BF16_ROWS"] = str(kit.args.moe_pair_rows)
    plan = [(case, 5, [case]) for case in ("TC-49", "TC-51", "TC-60")]
    plan += [(f"full-{repeat}", 1, []) for repeat in range(1, 4)]
    with server(kit, kit.args.image, "fast", volumes("fast"), extra_env=extra_env) as container:
        if not kit.dry and kit.args.moe_pair_rows is not None:
            actual = kit.http_json("/get_server_info")["config"].get("moe_pair_bf16_rows")
            if actual != kit.args.moe_pair_rows:
                raise ValueError(f"expected MoE pair cutoff {kit.args.moe_pair_rows}, got {actual}")
        for name, trials, scenarios in plan:
            result = kit.out / "fast" / f"{name}.json"
            subset = ["--scenarios", *scenarios] if scenarios else []
            kit.run(kit.args.tool_eval, "--base-url", f"http://127.0.0.1:{kit.args.port}/v1",
                    "--api-key", "local-only", "--model", "local-ai", "--hardmode", "--seed", "42",
                    "--no-think", "--temperature", "0", "--parallel", "1", "--trials", str(trials), "--no-live",
                    *subset, "--output-dir", kit.out / "fast" / f"{name}-runs", "--json-file", result,
                    output=kit.out / "fast" / f"{name}.log", timeout=5400, allow=(0, 2))
            if kit.dry:
                continue
            data = json.loads(result.read_text())
            if data["status"] != "completed" or data["total_scenarios"] != (1 if scenarios else 104):
                raise ValueError(f"incomplete {name} report")
            if scenarios:
                counts = data["trial_statistics"]["per_scenario"][name]["points"]
                if len(counts) != trials:
                    raise ValueError(f"incomplete trial scores for {name}")
            yield {"case": name, "report": str(result.relative_to(kit.out)), "trials": trials,
                   "score": data["final_score"], "warnings": data["safety_warnings"],
                   "version": data["tool_eval_bench_version"]}
        if kit.args.ttft_561:
            if kit.dry:
                kit.note("Measure uncached TTFT for exactly 561 prompt tokens")
            else:
                timing = sample_ttft(kit, container)
                kit.saved("ttft-561.json", timing)
                yield timing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue", choices=EXPECTED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    parser.add_argument("--image", default="hibana-flashnext-vision:v15-cloud-close-v2")
    parser.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/hibana-flashnext")
    parser.add_argument("--port", type=int, default=18889)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--start-timeout", type=int, default=1800)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tool-eval", default="tool-eval-bench")
    parser.add_argument("--moe-pair-rows", type=int, choices=(256, 1024))
    parser.add_argument("--ttft-561", action="store_true", help="record uncached 561-token TTFT for issue 40")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.ttft_561 and args.issue != "40":
        parser.error("--ttft-561 applies only to the issue 40 run")
    if not 1 <= args.port <= 65535 or args.context < 65536 or args.start_timeout < 1 or args.repeats < 2:
        parser.error("check the port, context, startup timeout and repeat count")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    args.recipe = args.recipe.resolve()
    args.profile, args.tuning = "fast", "v1.1"
    kit = Kit(args)
    handle_termination()
    estimate = EXPECTED[args.issue]
    kit.note(f"Expected runtime: {estimate} on a warm Spark with local images and models")

    def volumes(profile):
        args.profile = profile
        return volume_args(kit)

    rows = []
    workload = {"24": long_output, "33": agent_effort, "40": tool_quality}[args.issue]
    receipt = {"issue": int(args.issue), "image": args.image,
               "moe_pair_rows": args.moe_pair_rows, "status": "running"}
    try:
        for row in workload(kit, volumes):
            rows.append(row)
            kit.saved("results.json", rows)
        receipt["status"] = "dry-run" if kit.dry else "completed"
    except (Exception, KeyboardInterrupt) as error:
        receipt.update(status="aborted", error=str(error),
                       stop_run=isinstance(error, (MemoryFloor, ServerCleanupError, KeyboardInterrupt)))
        kit.note(str(error))
        return 1
    finally:
        kit.saved("summary.json", {**receipt, "records": len(rows), **kit.timing(estimate)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
