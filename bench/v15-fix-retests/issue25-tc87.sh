#!/usr/bin/env bash
set -euo pipefail
exec flock --nonblock --conflict-exit-code 75 /tmp/spark-gpu.lock python3 "$(dirname -- "$0")/tc87_bisect.py" "$@"
