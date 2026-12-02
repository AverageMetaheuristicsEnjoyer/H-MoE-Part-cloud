#!/bin/bash
set -u
echo "== BEFORE"
df -h /workspace-SR006.nfs2 /home/jovyan 2>&1 | tail -2
B=/workspace-SR006.nfs2/xandi281/encrypted-bundles
echo "== bundles before: $(ls -1 "$B" 2>/dev/null | wc -l) entries"
ls -1t "$B" 2>/dev/null | tail -n +4 | while read -r f; do
  [ -n "$f" ] || continue
  echo "rm -rf $B/$f"
  rm -rf "${B:?}/$f"
done
echo "== bundles after: $(ls -1 "$B" 2>/dev/null | wc -l) entries"
ls -1 "$B" 2>/dev/null | head -5
for d in /home/jovyan/hmoe-cloud/torch251-cu121 /home/jovyan/hmoe-cloud/te-venv; do
  echo "rm -rf $d"; rm -rf "${d:?}"
  [ -e "$d" ] && echo "STILL THERE: $d" || echo "gone: $d"
done
echo "== AFTER"
df -h /workspace-SR006.nfs2 /home/jovyan 2>&1 | tail -2
echo "== DONE"
