#!/usr/bin/env bash
# Downloads DeepSeek's checkpoint (510 GB) and BobClawblaw's 2-bit version (154 GB) at fixed revisions. Run it again after an
# interruption: it continues. Every file is checked against Hugging Face's checksum at the end.
set -euo pipefail; source "$(dirname "$0")/settings.env"; mkdir -p "$MODELS" "$LOGS"
get() { "$VENV/bin/hf" download "$1" --revision "$2" --local-dir "$3"; "$VENV/bin/hf" cache verify "$1" --revision "$2" --local-dir "$3" || { echo "checksum error in $3"; exit 1; }; }
get deepseek-ai/DeepSeek-V4.1-Flash-1214 8108c1f477ea07125394e8be834696f6f9b13cfe "$CKPT"
get BobClawblaw/DeepSeek-V4.1-Flash-1214-EXL3-2.0bpw-dense6bpw-mcg a3f98b4aa0574f488457ad3f40b545f79342034e "$EXL3"
echo "DOWNLOAD OK"
