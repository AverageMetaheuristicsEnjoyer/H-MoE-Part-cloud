#!/bin/bash
# CI eval entry: set the launcher PYTHONPATH then run the proven baseline-eval runner.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/third_party/Megatron-LM:$root/third_party/emerging-optimizers:$root/third_party/coat:$root"
if [ "${1:-}" = probe ]; then
  D=${HMOE_PROBE_DIR:?probe dir}
  if [ "${HMOE_CLEAN:-}" = 1 ]; then
    echo "== df before"; df -h /workspace-SR006.nfs3 | tail -1
    rm -rf "$D/data-cache"
    for s in coatact-nat8712e coatact-emu8712e warmmuon-mab softmuon-ma3 coatact-replicate2 mxfp8-adamwe mxfp8-muone; do
      find "$D" -maxdepth 1 -type d -name "*-$s" -exec find {} -name 'train-*.log' -delete \;
    done
    echo "== df after"; df -h /workspace-SR006.nfs3 | tail -1
    du -sh "$D"/* 2>/dev/null | sort -h | tail -8
    du -sh "$D"/hmoe-lionmoe-20261123/* 2>/dev/null | sort -h | tail -10
  fi
  if [ "${HMOE_CLEAN_CKPT:-}" = 1 ]; then
    for d in "$D"/review-ckpt-*; do
      case "$d" in *review-ckpt-lm) echo "keep $d";; *) echo "rm $d"; rm -rf "$d";; esac
    done
    echo "== df after ckpt"; df -h /workspace-SR006.nfs3 | tail -1
  fi
  if [ "${HMOE_CLEAN_LM_ROLL:-}" = 1 ]; then
    du -sh "$D"/review-ckpt-lm/iter_* 2>/dev/null
    rm -rf "$D"/review-ckpt-lm/iter_*
    echo "== df after lm-roll"; df -h /workspace-SR006.nfs3 | tail -1
    df -h /home/jovyan /workspace-SR006.nfs2 2>/dev/null | tail -2
  fi
  echo "== ls $D"; ls -la "$D" 2>&1 | head -30
  for f in partial-error.json eval-wrapper.stderr.log eval-wrapper.stdout.log progress.json result.json; do
    echo "== $f"; tail -40 "$D/$f" 2>&1
  done
  if [ "${HMOE_DS:-}" = 1 ]; then
    python3 - "$D/results.jsonl" <<'PY' 2>&1
import json, sys
for i, line in enumerate(open(sys.argv[1]).read().splitlines()):
    rec = json.loads(line)
    print("LINE", i, "type", rec.get("record_type"), "status", rec.get("status"), "ds_len", len(rec.get("downstream", [])), "meas_keys", sorted(rec.get("measurement", {}).keys())[:8])
    if rec.get("downstream"):
        print("DOWNSTREAM", json.dumps(rec["downstream"])[:1200])
PY
    exit 0
  fi
  if [ -n "${HMOE_LS_DIR:-}" ]; then
    echo "== ls parent"; ls -la --time-style=+%Y-%m-%d_%H:%M "$D" 2>/dev/null | head -14
    echo "== ls target"; ls -la --time-style=+%Y-%m-%d_%H:%M "$HMOE_LS_DIR" 2>/dev/null | head -14
  fi
  for d in "$D"/*/; do
    echo "== RUN $d"
    python3 - "$d/results.jsonl" <<'PY' 2>&1
import json, sys
try:
    rec = json.loads(open(sys.argv[1]).read().splitlines()[-1])
except Exception as e:
    print("no-results", e); raise SystemExit
def walk(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)): walk(v, pre + k + ".")
            elif any(t in k.lower() for t in ("loss", "iteration", "grad_norm", "step_s", "status", "exit")):
                print(pre + k, "=", v)
walk(rec)
PY
    grep -a -h -E 'Error|Traceback|AssertionError' "$d"/logs/*/train-*.log 2>/dev/null | tail -3
  done
  exit 0
fi
python "$root/scripts/review_stage_data.py" >/dev/null || { echo "DATA_FAIL"; exit 0; }
exec python scripts/lionmoe_baseline_eval_030.py "$@"
