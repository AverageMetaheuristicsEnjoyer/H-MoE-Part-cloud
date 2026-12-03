#!/bin/bash
# Read a Cloud.ru job's persisted log from the gateway filesystem and publish the tail to HF.
#
# The platform log API has a 1,000-calls/day account quota and returns 429 once it is spent, and
# \"mlsub logs\" hangs on a running job regardless. /home/jovyan/mlsub-logs/<job>/retry.000/rank.N/
# {stdout,stderr} is the same text the API serves; a CPU job can read it. Result lands at
# diag/relay-<job>.txt in the archive repo (a few kB, read back over the HF API).
#
#   ext_eval_relay.sh <job-id> [lines]
set -uo pipefail
job=${1:-${JOB_ID:-}}
lines=${2:-200}
if [ -z "$job" ]; then
  echo "EXT_EVAL_RELAY no job id"
  exit 0
fi
directory=/home/jovyan/mlsub-logs/$job
out=/tmp/relay-$job.txt
{
  echo "JOB=$job"
  echo "PATH=$directory"
  ls -la "$directory" 2>&1 | head -20
  find "$directory" -maxdepth 3 -type f 2>&1 | head -40
  for file in $(find "$directory" -maxdepth 3 -type f \( -name 'stdout' -o -name 'stderr' -o -name '*.log' \) 2>/dev/null | head -8); do
    echo "=== FILE $file"
    tail -n "$lines" "$file" 2>&1
  done
} > "$out" 2>&1
wc -c "$out"
tail -n 80 "$out"
python3 - "$job" "$out" <<'PYEOF'
import os
import sys

from huggingface_hub import HfApi

job, out = sys.argv[1], sys.argv[2]
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=out,
    path_in_repo="diag/relay-%s.txt" % job,
    repo_id="AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints",
    repo_type="model",
    commit_message="relay log for %s" % job,
)
print("EXT_EVAL_RELAY_UPLOADED diag/relay-%s.txt" % job)
PYEOF
echo "EXT_EVAL_RELAY_DONE"
exit 0
