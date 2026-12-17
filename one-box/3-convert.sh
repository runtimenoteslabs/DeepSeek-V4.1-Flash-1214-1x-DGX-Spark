#!/usr/bin/env bash
# Writes what the engine reads (~155 GB in $SHARDS): core weights and draft model as one-box files, the 2-bit experts as one file
# for fast SSD reads, the draft model's experts, and the constants of the Engram lookup. DeepSeek's checkpoint stays needed (the
# Engram tables are read from it); the 2-bit download can be deleted afterwards. Finished steps are skipped on a rerun.
set -euo pipefail; source "$(dirname "$0")/settings.env"; engine_env; source "$ENGINE/scripts/env.sh"; O=$SHARDS/rank0; mkdir -p "$O"; gpu_free
step() { local n=$1; shift; [ -e "$O/.done-$n" ] && { echo "$n: already done"; return; }; echo "$n ..."; "$@" 2>&1 | grep -v -i warn | tail -2; touch "$O/.done-$n"; }
export DS41_SHARD_EXPERTS=0   # the 4-bit experts are left out
step core "$SPARK_BIN" ds41-shard "$CKPT" "$O" 0 1
step draft-model "$SPARK_BIN" ds41-shard-mtp "$CKPT" "$O" 0 1
step pack "$SPARK_BIN" ds41-shard-pack "$O"
step draft-experts env CUDA_VISIBLE_DEVICES= "$SPARK_BIN" ds41-draft-store "$O"
step experts env CUDA_VISIBLE_DEVICES= "$SPARK_BIN" ds41-exl3-store "$EXL3" "$O"
step engram "$VENV/bin/python" "$ENGINE/reference/ds41/export_engram.py" --ckpt "$CKPT" --out "$SHARDS/engram.json"
du -sh "$SHARDS"; echo "CONVERT OK"
