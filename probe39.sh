#!/bin/bash
echo "===== se-arch tree"
find /home/jovyan/se-arch -maxdepth 2 -type d 2>/dev/null | head -20
echo "----- sizes"
for d in /home/jovyan/se-arch/*; do [ -e "$d" ] || continue; echo "	$(timeout 120 du -shx "$d" 2>/dev/null | cut -f1)	$d"; done | sort -h
echo "----- files"
find /home/jovyan/se-arch -maxdepth 2 -type f 2>/dev/null | head -15
echo "===== hmoe-cloud october dirs (nfs2)"
for d in /workspace-SR006.nfs2/hmoe-cloud/fp8-corrected-20260922-r1 /workspace-SR006.nfs2/hmoe-cloud/fp8-combined-20260924 /workspace-SR006.nfs2/hmoe-cloud/routing-audit /workspace-SR006.nfs2/hmoe-cloud/pretrain /workspace-SR006.nfs2/hmoe-cloud/slimadam-fc1-ab-20260924-v1; do
  echo "----- $d"; ls "$d" 2>/dev/null | head -6; echo "	 total: $(timeout 90 du -shx "$d" 2>/dev/null | cut -f1)"
done
echo "===== our campaign roots composition"
for d in /workspace-SR006.nfs3/hmoe-lionmoe-20261123/fullrun-016-v040 /workspace-SR006.nfs3/hmoe-lionmoe-20261123/fullrun-016-v044; do
  echo "----- $d"
  for sub in "$d"/*; do [ -e "$sub" ] || continue; echo "	$(timeout 60 du -shx "$sub" 2>/dev/null | cut -f1)	$sub"; done | sort -h | tail -8
done
echo "===== DONE"
