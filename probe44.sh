#!/bin/bash
set -u
export PYTHONUSERBASE=/home/jovyan/.local-te4
export PATH=$PYTHONUSERBASE/bin:$PATH
OUT=/tmp/mxfp8-progress.txt
: > "$OUT"
for entry in "adamw-activation:4b0e2e24-a123-4c9c-acae-d8dbcbc19664" "muon-activation:9c93b1d4-20dd-48ef-80fb-e51668fa3542" "adamw-states:09547f9b-49c9-47df-8e55-6902a9f71c5e" "muon-states:d9172be8-5213-46f8-9cc6-a44360a0981e"; do
  name=${entry%%:*}; id=${entry#*:}
  echo "===== $name $id" >> "$OUT"
  f=$(ls /home/jovyan/mlsub-logs/lm-mpi-job-$id/*/rank.0/stdout 2>/dev/null | head -1)
  if [ -z "$f" ]; then echo "  no stdout file" >> "$OUT"; continue; fi
  echo "  file=$f bytes=$(stat -c%s "$f")" >> "$OUT"
  grep -aoE 'iteration +[0-9]+/ *[0-9]+' "$f" 2>/dev/null | tail -2 | sed 's/^/  /' >> "$OUT"
  grep -aoE 'lm loss: [0-9.E+-]+' "$f" 2>/dev/null | tail -1 | sed 's/^/  /' >> "$OUT"
  grep -aoE 'HF_ROLLING[^ ]* iteration=[0-9]+' "$f" 2>/dev/null | tail -1 | sed 's/^/  /' >> "$OUT"
  grep -aoE 'TRAIN_EXIT=[0-9]+|Status: [A-Za-z]+' "$f" 2>/dev/null | tail -1 | sed 's/^/  /' >> "$OUT"
done
cat "$OUT"
python3 - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.upload_file(path_or_fileobj='/tmp/mxfp8-progress.txt', path_in_repo='diag/mxfp8-progress.txt',
                repo_id='AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints', repo_type='model',
                commit_message='mxfp8 progress relay')
print('UPLOADED')
EOF
echo "== DONE"
