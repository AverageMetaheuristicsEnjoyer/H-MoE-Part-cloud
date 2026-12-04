#!/bin/bash
set -u
export PYTHONUSERBASE=/home/jovyan/.local-te4
export PATH=$PYTHONUSERBASE/bin:$PATH
OUT=/tmp/sweep-progress.txt
: > "$OUT"
LIST=${SWEEP_JOB_LIST:-}
[ -n "$LIST" ] || { echo "no SWEEP_JOB_LIST" > "$OUT"; }
IFS=',' read -ra PAIRS <<< "$LIST"
for pair in "${PAIRS[@]:-}"; do
  [ -n "$pair" ] || continue
  tag=${pair%%:*}; id=${pair#*:}
  f=$(ls /home/jovyan/mlsub-logs/lm-mpi-job-$id/*/rank.0/stdout 2>/dev/null | tail -1)
  if [ -z "$f" ]; then echo "$tag no-stdout job=$id" >> "$OUT"; continue; fi
  node=$(grep -aoE 'SWEEP_NODE .*' "$f" 2>/dev/null | tail -1)
  prog=$(grep -aoE 'SWEEP_PROGRESS .*' "$f" 2>/dev/null | tail -1)
  res=$(grep -aoE 'SWEEP_RESULT .*' "$f" 2>/dev/null | tail -1)
  uns=$(grep -ac 'SWEEP_NODE_UNSUITABLE' "$f" 2>/dev/null)
  echo "$tag job=$id node=${node:-none}" >> "$OUT"
  echo "$tag progress=${prog:-none} unsuitable=${uns:-0}" >> "$OUT"
  [ -n "$res" ] && echo "$tag RESULT=$res" >> "$OUT"
done
cat "$OUT"
python3 - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.upload_file(path_or_fileobj='/tmp/sweep-progress.txt', path_in_repo='diag/sweep-progress.txt',
                repo_id='AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints', repo_type='model',
                commit_message='LR sweep progress relay')
print('UPLOADED')
EOF
