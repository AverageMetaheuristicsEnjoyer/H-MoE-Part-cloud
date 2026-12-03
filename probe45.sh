#!/bin/bash
set -u
export PYTHONUSERBASE=/home/jovyan/.local-te4
export PATH=$PYTHONUSERBASE/bin:$PATH
OUT=/tmp/mxfp8-rate.txt
: > "$OUT"
for entry in "adamw-activation:4b0e2e24-a123-4c9c-acae-d8dbcbc19664" "muon-activation:9c93b1d4-20dd-48ef-80fb-e51668fa3542" "adamw-states:09547f9b-49c9-47df-8e55-6902a9f71c5e" "muon-states:d9172be8-5213-46f8-9cc6-a44360a0981e"; do
  name=${entry%%:*}; id=${entry#*:}
  echo "===== $name" >> "$OUT"
  ls -d /home/jovyan/mlsub-logs/lm-mpi-job-$id/*/ 2>/dev/null | sed 's/^/  dir /' >> "$OUT"
  f=$(ls /home/jovyan/mlsub-logs/lm-mpi-job-$id/*/rank.0/stdout 2>/dev/null | tail -1)
  [ -z "$f" ] && { echo "  none" >> "$OUT"; continue; }
  grep -aoE '\[[0-9-]+ [0-9:.]+\] iteration +[0-9]+/' "$f" 2>/dev/null | head -1 | sed 's/^/  first /' >> "$OUT"
  grep -aoE '\[[0-9-]+ [0-9:.]+\] iteration +[0-9]+/' "$f" 2>/dev/null | tail -1 | sed 's/^/  last  /' >> "$OUT"
done
cat "$OUT"
python3 - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.upload_file(path_or_fileobj='/tmp/mxfp8-rate.txt', path_in_repo='diag/mxfp8-rate.txt',
                repo_id='AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints', repo_type='model',
                commit_message='mxfp8 rate relay')
print('UPLOADED')
EOF
