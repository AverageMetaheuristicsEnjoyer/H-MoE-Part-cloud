#!/bin/bash
set -u
export PYTHONUSERBASE=/home/jovyan/.local-te4
export PATH=$PYTHONUSERBASE/bin:$PATH
SRC=/workspace-SR006.nfs3/hmoe-lionmoe-20261123
OUT=/tmp/fullrun016-evidence-20261202.tar.gz
echo "== before"; df -h /home/jovyan 2>&1 | tail -1
echo "== raw scope"; du -shx "$SRC" 2>/dev/null
tar czf "$OUT" -C "$SRC" --exclude='*.pt' --exclude='final-c1f' --exclude='final-c2f' --exclude='final-f0c' --exclude='final-g4' --exclude='review-out' . 2>&1 | tail -2
ls -la "$OUT"
python3 - <<'EOF'
import os
from huggingface_hub import HfApi
p = '/tmp/fullrun016-evidence-20261202.tar.gz'
api = HfApi(token=os.environ['HF_TOKEN'])
info = api.upload_file(path_or_fileobj=p, path_in_repo='fullrun-016/_evidence/fullrun016-evidence-20261202.tar.gz',
                       repo_id='AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints', repo_type='model',
                       commit_message='Archive fullrun-016 logs, receipts, summaries and segment tails')
print('UPLOADED', getattr(info, 'commit_oid', info))
EOF
echo "== se-arch"
du -shx /home/jovyan/se-arch 2>/dev/null
rm -rf /home/jovyan/se-arch
[ -e /home/jovyan/se-arch ] && echo "STILL THERE: /home/jovyan/se-arch" || echo "gone: /home/jovyan/se-arch"
echo "== after"; df -h /home/jovyan 2>&1 | tail -1
echo "== DONE"
