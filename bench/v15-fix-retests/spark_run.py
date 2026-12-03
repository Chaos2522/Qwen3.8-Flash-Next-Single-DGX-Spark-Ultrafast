"""Build, test, and restore the pre-run Spark service under one GPU lock."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import urllib.request

import retest
from spark_runner import Kit, handle_termination


IMAGE = "hibana-flashnext-vision:v15-cloud-close-v3"
EXPECTED = "4–10 hours on a Spark with cached images and weights; cold builds can take longer"
RUNS = (
    ("40", "issue40-moe1024", ("--moe-pair-rows", "1024", "--ttft-561"),
     "#40 at 1024 rows: TC-49/51/60 × 5, three full suites, and uncached 561-token TTFT"),
    ("40", "issue40-moe256", ("--moe-pair-rows", "256", "--ttft-561"),
     "#40 at 256 rows: TC-49/51/60 × 5, three full suites, and uncached 561-token TTFT"),
    ("24", "issue24", (), "#24: long lists and essays × 5 on fast and exact"),
    ("33", "issue33", (), "#33: six agent tasks at low, medium, and xhigh effort, two repeats"),
)
INSPECT = ('{"id":{{json .Id}},"image":{{json .Config.Image}},"image_id":{{json .Image}},'
           '"running":{{json .State.Running}},"auto_remove":{{json .HostConfig.AutoRemove}},'
           '"compose_project":{{json (index .Config.Labels "com.docker.compose.project")}},'
           '"compose_files":{{json (index .Config.Labels "com.docker.compose.project.config_files")}}}')
GATEWAY = "http://127.0.0.1:30002"
STANDALONE = "http://127.0.0.1:8888"


def inspect_container(run, name):
    try:
        return json.loads(run("docker", "inspect", "--type", "container", "--format", INSPECT, name, timeout=15))
    except subprocess.CalledProcessError as error:
        if "No such" in (error.output or ""):
            return None
        raise


def recovery_run(*args, timeout=120, check=True):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=timeout, check=False)
    result.stdout = result.stdout.strip()
    if check:
        result.check_returncode()
    return result.stdout


def snapshot(kit):
    args = kit.args
    original = inspect_container(kit.run, args.serving_container)
    if original is None or not original["running"]:
        raise RuntimeError(f"{args.serving_container} is not running; no serving baseline to restore")
    gateway = bool(args.gateway_unit and
                   kit.run("systemctl", "--user", "is-active", args.gateway_unit, timeout=15, check=False) == "active")
    if original["auto_remove"] and not gateway:
        raise RuntimeError("the standalone serving container is configured to remove itself when stopped")
    return {**original, "name": args.serving_container, "gateway_unit": args.gateway_unit if gateway else "",
            "url": args.restore_url or (GATEWAY if gateway else STANDALONE), "model": args.restore_model}


def pause(kit, original):
    if original["gateway_unit"]:
        kit.run("systemctl", "--user", "stop", original["gateway_unit"], timeout=120)
    current = inspect_container(kit.run, original["name"])
    if current and current["running"]:
        if current["id"] != original["id"]:
            raise RuntimeError("serving container changed after the snapshot")
        kit.run("docker", "stop", "--time", "60", original["id"], timeout=75)
    current = inspect_container(kit.run, original["name"])
    if current and current["running"]:
        raise RuntimeError("serving container is still running")


def smoke(original, timeout):
    endpoint = original["url"].rstrip("/") + "/v1/chat/completions"
    payload = {"model": original["model"], "temperature": 0, "max_tokens": 12,
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": "Reply with OK."}]}
    request = urllib.request.Request(endpoint, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    deadline = time.monotonic() + timeout
    last_error = "no reply"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=min(120, max(1, deadline - time.monotonic()))) as response:
                data = json.load(response)
                if (data["choices"][0]["message"].get("content") or "").strip():
                    return {"http": response.status, "text_returned": True}
                last_error = "empty completion"
        except (OSError, ValueError, KeyError, IndexError) as error:
            last_error = str(error)
        time.sleep(3)
    raise RuntimeError(f"the original serving endpoint did not answer: {last_error}")


def stop_remaining_test_servers(kit):
    for _, name, _, _ in RUNS:
        for path in sorted((kit.out / name).glob("*/config.json")):
            container = json.loads(path.read_text()).get("container")
            if not container:
                continue
            if not container.startswith("v15-retest-"):
                raise RuntimeError(f"unexpected test container in {path}")
            state = inspect_container(recovery_run, container)
            if state and state["running"]:
                kit.note(f"Stop remaining test container {container}")
                recovery_run("docker", "kill", state["id"], timeout=20)
                state = inspect_container(recovery_run, container)
                if state and state["running"]:
                    raise RuntimeError(f"{container} is still running after cleanup")


def restore(kit, original):
    stop_remaining_test_servers(kit)
    if original["gateway_unit"]:
        kit.note(f"Restore {original['gateway_unit']} and reload {original['model']}")
        recovery_run("systemctl", "--user", "start", original["gateway_unit"])
    else:
        kit.note(f"Restart the original container {original['id']}")
        recovery_run("docker", "start", original["id"])
    response = smoke(original, kit.args.start_timeout)
    current = inspect_container(recovery_run, original["name"])
    fields = ("image_id", "image", "compose_project", "compose_files")
    if not current or not current["running"] or any(current[k] != original[k] for k in fields):
        raise RuntimeError("the responding server does not match the original image and Compose stack")
    if not original["gateway_unit"] and current["id"] != original["id"]:
        raise RuntimeError("the original standalone container was not restored")
    return {**response, "image": current["image"], "image_id": current["image_id"], "id": current["id"]}


def plan(args):
    print("Acquire flock /tmp/spark-gpu.lock for the whole live run.")
    print(f"Record {args.serving_container}, its image ID and Compose stack, and the gateway state.")
    print("Pause the recorded service and verify that its container is stopped.")
    print(f"Build {IMAGE} once with Docker's existing build cache. Keep images and kernel caches.")
    for _, _, _, label in RUNS:
        print(f"Run {label}.")
    print("Stop the test on MemAvailable < 12 GiB and keep partial JSON receipts.")
    print("Restore the recorded service, send a real chat request, and verify the image and stack.")
    print(f"Write one summary.md and JSON receipts under {args.out}.")
    print("Leave #25 available as the separate bench/v15-fix-retests/issue25-tc87.sh command.")


def save_summary(kit, receipt):
    kit.saved("summary.json", receipt)
    lines = ["# v1.5 Spark test run", "", f"Status **{receipt['status']}**.",
             f"Image `{IMAGE}`.", f"Elapsed {receipt['elapsed_seconds'] / 60:.1f} minutes.", ""]
    if receipt.get("error"):
        lines += [f"Run error: {receipt['error']}", ""]
    if receipt.get("restore"):
        details = receipt["restore"]
        restore_note = "verified a chat response" if details.get("text_returned") else details.get("error", "not needed")
        lines += [f"Restoration: {restore_note}.", ""]
    for row in receipt["runs"]:
        lines += [f"- [{row['name']}]({row['name']}/summary.json) · {row['status']}"
                  f" · {row.get('records', 0)} records"]
        if "ttft_ms" in row:
            lines[-1] += f" · uncached 561-token TTFT {row['ttft_ms']:.1f} ms"
        if row.get("error"):
            lines += [f"  - Error: {row['error']}"]
        for evaluation in row.get("full_suites", []):
            lines += [f"  - {evaluation['case']} · score {evaluation['score']} · "
                      f"{len(evaluation['warnings'])} warnings"]
    (kit.out / "summary.md").write_text("\n".join(lines) + "\n")


def run(kit):
    args = kit.args
    original = None
    restore_required = False
    summary = {"status": "completed", "runs": []}
    try:
        original = snapshot(kit)
        kit.saved("serving-before.json", original)
        summary["commit"] = kit.run("git", "-C", retest.RECIPE, "rev-parse", "HEAD")
        restore_required = True
        pause(kit, original)
        kit.run("docker", "build", "-t", IMAGE, retest.RECIPE, output=kit.out / "build.log", timeout=10800)
        summary["image_id"] = kit.run("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE)
        for issue, name, options, label in RUNS:
            kit.note(label)
            output = kit.out / name
            code = retest.main([issue, "--out", str(output), "--image", IMAGE,
                                "--port", str(args.port), "--hf-cache", str(args.hf_cache),
                                "--data-dir", str(args.data_dir), "--start-timeout", str(args.start_timeout),
                                "--tool-eval", args.tool_eval, *options])
            row = json.loads((output / "summary.json").read_text())
            row["name"] = name
            ttft = output / "ttft-561.json"
            if ttft.is_file():
                row["ttft_ms"] = json.loads(ttft.read_text())["ttft_ms"]
            results = output / "results.json"
            if issue == "40" and results.is_file():
                row["full_suites"] = [entry for entry in json.loads(results.read_text())
                                      if entry["case"].startswith("full-")]
            summary["runs"].append(row)
            low = row["minimum_available_kib"]
            if low is not None:
                kit.low_kib = low if kit.low_kib is None else min(kit.low_kib, low)
            if row.get("stop_run"):
                raise RuntimeError(row.get("error") or "test run interrupted")
            kit.check_memory()
            if code:
                summary["status"] = "partial"
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="aborted", error=str(error) or "test run interrupted")
        kit.note(summary["error"])
    finally:
        if restore_required:
            try:
                summary["restore"] = restore(kit, original)
            except (Exception, KeyboardInterrupt) as error:
                summary["restore"] = {"error": str(error) or "restoration interrupted"}
                summary["status"] = "restore-failed"
                kit.note(summary["restore"]["error"])
            kit.saved("restoration.json", summary["restore"])
        save_summary(kit, {**summary, **kit.timing(EXPECTED)})
    return 0 if summary["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--out", type=Path, default=Path("results") / f"v15-decisions-{stamp}")
    parser.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/hibana-flashnext")
    parser.add_argument("--port", type=int, default=18889)
    parser.add_argument("--start-timeout", type=int, default=1800)
    parser.add_argument("--tool-eval", default="tool-eval-bench")
    parser.add_argument("--serving-container", default="hibana-flashnext")
    parser.add_argument("--gateway-unit", default="llama-swap.service")
    parser.add_argument("--restore-url", help="OpenAI base URL without /v1 for the pre-run service")
    parser.add_argument("--restore-model", default="qwen3.8-flash-next-hibana-fast")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(f"Expected total runtime: {EXPECTED}.", flush=True)
    if args.dry_run:
        plan(args)
        return 0
    if not 1 <= args.port <= 65535 or args.start_timeout < 1:
        parser.error("invalid port or startup timeout")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    handle_termination()
    return run(Kit(args))


if __name__ == "__main__":
    raise SystemExit(main())
