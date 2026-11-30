#!/usr/bin/env bash
# Focused MXFP8 unit tests plus two real MoE training steps on Cloud.ru.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
if [[ ${MLSUB_IMAGE:-} != torch28 ]]; then
  echo "MXFP8 smoke requires mlsub --image torch28; MLSUB_IMAGE=${MLSUB_IMAGE:-unset}" >&2
  exit 2
fi

df -h /home/jovyan /workspace-SR006.nfs2 /workspace-SR006.nfs3 /tmp 2>/dev/null || true
df -i /home/jovyan /workspace-SR006.nfs2 /workspace-SR006.nfs3 /tmp 2>/dev/null || true
export PYTHONPATH="$root/third_party/Megatron-LM:$root/third_party/emerging-optimizers:$root"
python -m pytest tests/test_mxfp8_emulation.py tests/test_mxfp8_triton.py -q

export STAGE3_MOE_FP8_COMPUTE_ARGS="--fp8-format hybrid --fp8-recipe mxfp8"
export STAGE3_MOE_FP8_BACKEND=emulated
export STAGE3_MOE_MXFP8_TRITON=${STAGE3_MOE_MXFP8_TRITON:-1}
export STAGE3_MOE_MICRO_BATCH=${STAGE3_MOE_MICRO_BATCH:-13}
export STAGE3_MOE_LOG_ROOT=${STAGE3_MOE_LOG_ROOT:-/workspace-SR006.nfs3/hmoe-cloud/pretrain}
export STAGE3_MOE_DATA_CACHE_PATH=${STAGE3_MOE_DATA_CACHE_PATH:-/tmp/stage3-mxfp8-smoke-cache}
export STAGE3_MOE_RUN_SUFFIX=${STAGE3_MOE_RUN_SUFFIX:-mxfp8-delivery-smoke}
export STAGE3_MOE_PROPAGATE_EXIT=1
bash "$root/scripts/run_stage3_moe_pretrain.sh" \
  "${STAGE3_MOE_ARM:-adamw_fp8gemm_state_fp32}" mxfp8-smoke
echo "MXFP8_SMOKE_EXIT=0"
