"""Dedicated Spark runner adapted from Hibana's GB10 comparison kit (draft #8)."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time
import uuid


FLOOR_KIB = 12 * 1024**2


class MemoryFloor(RuntimeError):
    """The shared memory floor was crossed during the run."""


class ServerCleanupError(RuntimeError):
    """An owned benchmark container could not be stopped."""


class Kit:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.dry = args.dry_run
        self.out.mkdir(parents=True, exist_ok=True)
        self.transcript = self.out / "commands.log"
        self.started = time.monotonic()
        self.low_kib = None

    def note(self, text):
        print(text, flush=True)
        with self.transcript.open("a") as log:
            print(text, file=log)

    def check_memory(self):
        if self.dry:
            return
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1])
                self.low_kib = available if self.low_kib is None else min(self.low_kib, available)
                if self.low_kib < FLOOR_KIB:
                    raise MemoryFloor(f"Spark MemAvailable crossed 12 GiB ({self.low_kib / 1024**2:.2f} GiB)")
                return
        raise RuntimeError("MemAvailable is missing from /proc/meminfo")

    def timing(self, estimate):
        return {"expected_runtime": estimate, "elapsed_seconds": round(time.monotonic() - self.started, 2),
                "memory_floor_kib": FLOOR_KIB, "minimum_available_kib": self.low_kib}

    def run(self, *args, output=None, timeout=900, check=True, allow=(0,)):
        command = tuple(map(str, args))
        self.note(f"$ {shlex.join(command)}" + (f" > {output}" if output else ""))
        if self.dry:
            return ""
        self.check_memory()
        output = Path(output).open("wb") if output else None
        try:
            with subprocess.Popen(command, stdout=output or subprocess.PIPE, stderr=subprocess.STDOUT,
                                  start_new_session=True) as process:
                deadline = time.monotonic() + timeout
                try:
                    while True:
                        self.check_memory()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, timeout)
                        try:
                            data, _ = process.communicate(timeout=min(0.25, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    self.check_memory()
                except BaseException:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    raise
                text = data.decode(errors="replace").strip() if data else ""
                if check and process.returncode not in allow:
                    raise subprocess.CalledProcessError(process.returncode, command, output=text)
                return text
        finally:
            if output:
                output.close()

    def saved(self, name, value):
        path = self.out / name
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        pending.replace(path)

    def http_json(self, path, body=None, timeout=900):
        url = f"http://127.0.0.1:{self.args.port}{path}"
        # The request is sent via stdin's file equivalent and never included in the command log.
        if body is None:
            data = self.run("curl", "-fsS", url, timeout=timeout)
        else:
            import tempfile

            with tempfile.NamedTemporaryFile(mode="w") as payload:
                json.dump(body, payload)
                payload.flush()
                data = self.run("curl", "-fsS", "-H", "Content-Type: application/json",
                                "--data-binary", f"@{payload.name}", url, timeout=timeout)
        return {} if self.dry else json.loads(data)


def mount(path, dest, readonly=False):
    return ("--mount", f"type=bind,source={path},target={dest}" + (",readonly" if readonly else ""))


def volume_args(kit):
    args = kit.args
    cache = args.hf_cache.expanduser().resolve()
    data = args.data_dir.expanduser().resolve()
    jit = data / "v15-retests-jit"
    if not kit.dry:
        for path in (cache, data):
            if not path.is_dir():
                raise ValueError(f"populate the model cache first: {path}")
        jit.mkdir(exist_ok=True)
    return [
        *mount(cache, "/hf"), *mount(data, "/data"), *mount(jit, "/root/.cache"),
        "-e", "HIBANA_HF_CACHE=/hf", "-e", "HIBANA_RESULTS=/data", "-e", "HF_HUB_OFFLINE=1",
        "-e", f"TUNING={args.tuning}", "-e", f"PROFILE={args.profile}",
        "-e", "PROPOSER=mtp", "-e", "PYTHONUNBUFFERED=1",
    ]


@contextmanager
def server(kit, image, label, volumes, *, extra_env=None):
    args = kit.args
    capture = kit.out / label
    name = f"v15-retest-{uuid.uuid4().hex[:12]}"
    env = {"PORT": str(args.port), "HOST": "127.0.0.1", "CONTEXT": str(args.context),
           "HOST_FLOOR_GIB": "12", "HIBANA_VISION": "1", "HIBANA_SSD_DIR": "/capture/ssd",
           **(extra_env or {})}
    env_args = [item for key, value in env.items() for item in ("-e", f"{key}={value}")]
    if not kit.dry:
        kit.check_memory()
        capture.mkdir()
        with socket.socket() as check:
            check.bind(("127.0.0.1", args.port))
        kit.saved(f"{label}/config.json", {"image": image, "profile": args.profile, "tuning": args.tuning,
                                         "environment": env, "container": name})
    try:
        kit.run("docker", "create", "--name", name, "--pull", "never", "--init", "--gpus", "all",
                "--network", "host", "--ipc", "host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                *volumes, *env_args, *mount(capture, "/capture"),
                *mount(args.recipe / "tools/serve.sh", "/serve.sh", True),
                "--entrypoint", "/bin/bash", image, "/serve.sh", timeout=60)
        kit.run("docker", "start", name, timeout=60)
        if not kit.dry:
            deadline = time.monotonic() + args.start_timeout
            while time.monotonic() < deadline:
                if kit.run("docker", "inspect", "--format", "{{.State.Running}}", name, timeout=5) != "true":
                    raise RuntimeError("test server exited before readiness")
                try:
                    kit.http_json("/health", timeout=5)
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    time.sleep(0.25)
            else:
                raise TimeoutError("test server did not become ready")
        yield name
    finally:
        if not kit.dry:
            try:
                stop_server(kit, name)
            finally:
                with (capture / "server.log").open("wb") as log:
                    try:
                        subprocess.run(["docker", "logs", name], stdout=log, stderr=subprocess.STDOUT,
                                       timeout=15, check=False)
                    except (OSError, subprocess.SubprocessError) as error:
                        kit.note(f"Could not collect {name} logs: {error}")


def stop_server(kit, name):
    def running():
        query = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}}", name],
                               capture_output=True, text=True, timeout=10, check=False)
        if query.returncode and "No such" not in query.stderr:
            raise ServerCleanupError(query.stderr.strip())
        return query.stdout.strip() == "true"

    if not running():
        return
    try:
        kit.run("docker", "stop", "--time", "10", name, timeout=20, check=False)
    finally:
        if running():
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=15, check=False)
        if running():
            raise ServerCleanupError(f"owned test server {name} is still running")


def handle_termination():
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
