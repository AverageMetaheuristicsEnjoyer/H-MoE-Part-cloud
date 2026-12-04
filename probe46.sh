#!/bin/bash
set -u
export PYTHONUSERBASE=/home/jovyan/.local-te4
export PATH=$PYTHONUSERBASE/bin:$PATH
OUT=/tmp/sweep-results-relay.txt
: > "$OUT"
for entry in "A1:d4e9a35b-0218-4dde-85ff-8eb314f44f26" "A2:ef095965-f8c6-480c-9167-eb4a1ccda500" "A3:808910fe-92d9-4e7b-ae74-af0e907af9df" "A4:b48fd330-edbc-4d2b-8385-1476cfb3019b" "A5:bc6bd81f-ae60-4bd0-b665-5e2dd294cadc"; do
  tag=${entry%%:*}; id=${entry#*:}
  echo "===== $tag $id" >> "$OUT"
  f=$(ls /home/jovyan/mlsub-logs/lm-mpi-job-$id/*/rank.0/stdout 2>/dev/null | tail -1)
  if [ -z "$f" ]; then echo "  no stdout" >> "$OUT"; continue; fi
  grep -aoE 'SWEEP_RESULT .*' "$f" 2>/dev/null | tail -1 >> "$OUT"
  grep -aoE 'SWEEP_CONFIG .*' "$f" 2>/dev/null | tail -1 >> "$OUT"
  grep -aoE 'iteration +[0-9]+/ *17242' "$f" 2>/dev/null | tail -1 | sed 's/^/  last /' >> "$OUT"
done
wc -c "$OUT"
python3 - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.upload_file(path_or_fileobj='/tmp/sweep-results-relay.txt', path_in_repo='diag/sweep-lr-results.txt',
                repo_id='AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints', repo_type='model',
                commit_message='LR sweep results relay')
print('UPLOADED')
EOF
