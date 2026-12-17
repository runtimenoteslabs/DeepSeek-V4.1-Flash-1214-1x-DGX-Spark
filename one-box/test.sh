#!/usr/bin/env bash
# test.sh NAME [args] : runs tests/NAME.py against the running server. ask (fixed answers), think (thinking mode and a tool call),
# needle (codes hidden in prompts up to 24K tokens), long 8000 64000 (longer ones, set CONTEXT first), mix_bench (speed on 12 prompts and
# a hash of the text), users 1 2 3 4 (several requests at once, set USERS=4 first).
set -euo pipefail; source "$(dirname "$0")/settings.env"; export CKPT LOGS ENGINE PORT; n=${1:?which test}; shift; mkdir -p "$LOGS"
exec "$VENV/bin/python" "$ROOT/tests/$n.py" "$@"
