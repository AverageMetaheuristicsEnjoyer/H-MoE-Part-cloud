#!/bin/bash
set -u
export PYTHONUSERBASE=/home/jovyan/.local-te4
export PATH=$PYTHONUSERBASE/bin:$PATH
OUT=/tmp/sweep-progress.txt
: > "$OUT"
for pair in A1:261c9587-5eed-4c12-a2d4-d79941a149a3 A2:d4aeac10-ef62-44e7-a4c0-47ab7ef7ea03 A3:afc3e0cf-6bf3-494a-b405-0ef96af2e57c A4:a7a9c6bc-b47f-4fff-bc12-2909a9fd41d5 A5:baf42625-03d3-416e-ab47-ae8dae7aa94b; do
  tag=${pair%%:*}; id=${pair#*:}
  f=$(ls /home/jovyan/mlsub-logs/lm-mpi-job-$id/*/rank.0/stdout 2>/dev/null | tail -1)
  if [ -z "$f" ]; then echo "$tag no-stdout" >> "$OUT"; continue; fi
  line=$(grep -aoE 'SWEEP_PROGRESS .*' "$f" 2>/dev/null | tail -1)
  res=$(grep -aoE 'SWEEP_RESULT .*' "$f" 2>/dev/null | tail -1)
  echo "$tag progress=${line:-none}" >> "$OUT"
  if [ -n "$res" ]; then echo "$tag RESULT=$res" >> "$OUT"; fi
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
