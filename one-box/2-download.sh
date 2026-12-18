#!/usr/bin/env bash
# 2-download.sh            DeepSeek's checkpoint (510 GB) and BobClawblaw's 2-bit version (154 GB), the input for 3-convert.sh
# 2-download.sh converted  what 3-convert.sh writes (151 GB) and from DeepSeek only what the engine reads while it runs: the Engram
#                          tables, tokenizer and prompt code (203 GB). Skip 3-convert.sh then.
# Fixed revisions. Run it again after an interruption: it continues. Every file is checked against Hugging Face's checksum at the end.
set -euo pipefail; source "$(dirname "$0")/settings.env"; mkdir -p "$MODELS" "$LOGS"
get() { local repo=$1 rev=$2 dir=$3; shift 3; "$VENV/bin/hf" download "$repo" --revision "$rev" --local-dir "$dir" "$@"; "$VENV/bin/hf" cache verify "$repo" --revision "$rev" --local-dir "$dir" || { echo "checksum error in $dir"; exit 1; }; }
DEEPSEEK="deepseek-ai/DeepSeek-V4.1-Flash-1214 8108c1f477ea07125394e8be834696f6f9b13cfe"
case "${1:-}" in
converted) get runtimenoteslabs/DeepSeek-V4.1-Flash-1214-2bit-1x-DGX-Spark b2e1b37b1d4736e751099fd7151c337d58fb7d38 "$SHARDS"
  get $DEEPSEEK "$CKPT" --include "model-0004[78]-of-00048.safetensors" --include "*.json" --include "*.jinja" --include "encoding/*" --include LICENSE;;
"") get $DEEPSEEK "$CKPT"; get BobClawblaw/DeepSeek-V4.1-Flash-1214-EXL3-2.0bpw-dense6bpw-mcg a3f98b4aa0574f488457ad3f40b545f79342034e "$EXL3";;
*) echo "usage: 2-download.sh [converted]"; exit 2;;
esac
echo "DOWNLOAD OK"
