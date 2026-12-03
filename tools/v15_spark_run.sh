#!/usr/bin/env bash
set -euo pipefail

runner="$(dirname -- "$0")/../bench/v15-fix-retests/spark_run.py"
for arg in "$@"; do
    case "$arg" in
        --dry-run | --help | -h) exec python3 "$runner" "$@" ;;
    esac
done
exec flock --nonblock --conflict-exit-code 75 /tmp/spark-gpu.lock python3 "$runner" "$@"
