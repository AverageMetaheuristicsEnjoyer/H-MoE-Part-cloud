#!/bin/bash
for d in /workspace-SR006.nfs2/hmoe-checkpoints/stage3-1c-mb4/1c /workspace-SR006.nfs3/hmoe-checkpoints/stage3/trunk; do
  echo "===== $d"
  ls -la "$d" 2>&1 | head -8
  for a in "$d"/*; do
    [ -d "$a" ] || continue
    echo "  -- $(basename $a)"; ls "$a" 2>/dev/null | head -4
  done
done
echo "== DONE"
