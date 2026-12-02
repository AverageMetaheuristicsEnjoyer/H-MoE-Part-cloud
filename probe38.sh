#!/bin/bash
for M in /workspace-SR006.nfs3 /workspace-SR006.nfs2 /home/jovyan; do
  for d in xandi281 hmoe-cloud se-arch; do
    p="$M/$d"
    [ -d "$p" ] || continue
    echo "===== $p"
    du -shx "$p" 2>/dev/null
    for c in "$p"/*; do
      [ -e "$c" ] || continue
      s=$(timeout 120 du -shx "$c" 2>/dev/null | cut -f1)
      echo "	$s	$c"
    done | sort -h | tail -30
  done
done
echo "===== CAMPAIGN /workspace-SR006.nfs3/hmoe-lionmoe-20261123"
for c in /workspace-SR006.nfs3/hmoe-lionmoe-20261123/*; do
  [ -e "$c" ] || continue
  s=$(timeout 120 du -shx "$c" 2>/dev/null | cut -f1)
  echo "	$s	$c"
done | sort -h
echo "===== DONE"
