#!/bin/bash
for M in /workspace-SR006.nfs3 /workspace-SR006.nfs2 /home/jovyan; do
  echo "===== MOUNT $M"
  df -h "$M" 2>&1 | tail -1
  df -i "$M" 2>&1 | tail -1
  echo "----- first level:"
  for d in "$M"/*; do
    [ -d "$d" ] || continue
    s=$(timeout 300 du -shx "$d" 2>/dev/null | cut -f1)
    echo "$s	$d"
  done | sort -h
  echo "----- files at first level:"
  find "$M" -maxdepth 1 -type f -printf '%s %p\n' 2>/dev/null | sort -n | tail -5
done
echo "===== DONE"
