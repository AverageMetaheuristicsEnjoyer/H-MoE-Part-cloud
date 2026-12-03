#!/bin/bash
# Extended FineWeb-Edu validation eval (32,768 blocks x 1,025 tokens) -- entry point.
#
#   ext_eval_32768.sh probe                 verify the block file, manifest, volumes, HF prefixes
#   ext_eval_32768.sh eval <tag> [--repeat] score one weights-only checkpoint on all prefixes
#
# Tags: lm5r50ec | lmlinrevr50 | lm3block | october-r50. The real work lives in
# scripts/lionmoe_ext_eval_32768.py; the block loop itself is stage3_moe/ext_block_eval.py,
# installed by the launcher mode eval-ext-blocks. Every path exits 0 on purpose so the
# platform keeps the logs; the verdict is the EXT_EVAL_* line and the metrics JSON.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root/scripts:$root/third_party/Megatron-LM:$root${PYTHONPATH:+:$PYTHONPATH}"
mode=${1:-${EXT_EVAL_MODE:-probe}}
tag=${2:-${EXT_EVAL_TAG:-}}
shift 2 2>/dev/null || shift 1 2>/dev/null || true
echo "EXT_EVAL_ENTRY mode=$mode tag=$tag root=$root"
python3 scripts/lionmoe_ext_eval_32768.py "$mode" "$tag" "$@"
code=$?
echo "EXT_EVAL_EXIT=$code"
exit 0
