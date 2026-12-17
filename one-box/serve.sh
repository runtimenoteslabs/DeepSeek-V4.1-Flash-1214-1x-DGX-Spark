#!/usr/bin/env bash
# serve.sh start|stop|status : OpenAI-compatible API on http://127.0.0.1:$PORT/v1. guard.sh kills the engine if memory runs low.
set -uo pipefail; source "$(dirname "$0")/settings.env"; engine_env; mkdir -p "$LOGS" "$ROOT/tmp"; S=$ROOT/tmp/engine.sock; F=$ROOT/tmp/ready
export SPARK_ENV=$ROOT/tmp/spark.env; : > "$SPARK_ENV"   # the engine wants a settings file; ours come from settings.env
 pid() { pgrep -f "[s]park-engine ds41-serve .*$S"; }
case "${1:-}" in
start)
  pid > /dev/null && { echo "already running"; exit 0; }; gpu_free || exit 1; rm -f "$S" "$F"; mv -f "$LOGS/engine.log" "$LOGS/engine.previous.log" 2> /dev/null
  setsid nohup bash "$ENGINE/engine-rs/serve/ds41-rank.sh" 0 "$S" 127.0.0.1 1 > "$LOGS/engine.log" 2>&1 < /dev/null &
  setsid nohup bash "$ROOT/guard.sh" "$S" "$GUARD_MIB" > "$LOGS/guard.log" 2>&1 < /dev/null &
  for _ in $(seq 300); do grep -q "\[ds41-serve\] ready" "$LOGS/engine.log" 2> /dev/null && break; sleep 1
    pid > /dev/null || { sleep 2; pid > /dev/null || { echo "The engine stopped:"; tail -15 "$LOGS/engine.log" | cut -c1-300; grep killed "$LOGS/guard.log"; exit 1; }; }; done
  cap=$(grep -o "(max context [0-9]*)" "$LOGS/engine.log" | tr -dc 0-9); [ -n "$cap" ] || { echo "not ready after 5 minutes, see $LOGS/engine.log"; exit 1; }; echo "$cap" > "$F"
  GLM53_SERVE_MAX_SEQS=$DS41_SERVE_STORES setsid nohup "$VENV/bin/python" "$ENGINE/engine-rs/serve/ds41_server.py" --socket "$S" --host 127.0.0.1 --port "$PORT" --model-dir "$CKPT" \
    --model-name "$DS41_MODEL_NAME" --vision off --canvas-dir "/dev/shm/ds41-mm-$UID" --ready-file "$F" > "$LOGS/api.log" 2>&1 < /dev/null &
  for _ in $(seq 60); do curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { echo "ready: http://127.0.0.1:$PORT/v1, up to $cap tokens"; exit 0; }; sleep 1; done
  echo "The API did not start:"; tail -10 "$LOGS/api.log"; exit 1;;
stop) pkill -f "[d]s41_server.py --socket $S"; p=$(pid) && kill $p; for _ in $(seq 40); do pid > /dev/null || break; sleep 0.5; done; p=$(pid) && kill -9 $p; rm -f "$S" "$F"; echo stopped;;
status) pid > /dev/null && echo running || echo stopped; tail -1 "$LOGS/guard.log" 2> /dev/null;;
*) echo "usage: serve.sh start|stop|status"; exit 2;;
esac
