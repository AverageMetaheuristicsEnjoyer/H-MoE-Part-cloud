"""Learning-rate sweep runner: one full-length dp1 run of the production MoE.

Env:
  SWEEP_TAG          unique label, used for the log directory
  SWEEP_ADAM_SCALE   multiplier on the AdamW group's LR (base 1.63e-3)
  SWEEP_MUON_SCALE   multiplier on the Muon group's LR (base 1.63e-3, independent of AdamW)
  SWEEP_SEED         default 1234
  SWEEP_EVAL_INTERVAL default 1000

No checkpoints (save-interval beyond the run, save path on the pod /tmp) and no wall-clock cap of
our own: the platform runs the job to the end. One SWEEP_RESULT line at the end carries the metric.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BASE_LR = 1.63e-3


def main():
    tag = os.environ["SWEEP_TAG"]
    adam = float(os.environ.get("SWEEP_ADAM_SCALE", "1"))
    muon = float(os.environ.get("SWEEP_MUON_SCALE", "1"))
    log_root = Path("/tmp/sweep-logs") / tag
    lr = BASE_LR * adam
    env = dict(os.environ)
    env.update({
        "STAGE3_MOE_LR": f"{lr:.6g}",
        "STAGE3_MOE_MIN_LR": f"{lr / 10:.6g}",
        # The scheduler writes the scaled lr into every group; this factor restores the Muon group
        # to base_lr * muon scale while AdamW keeps base_lr * adam scale.
        "STAGE3_MOE_MUON_LR_SCALE": f"{muon / adam:.17g}",
        "STAGE3_MOE_MUON_VARIANT": "muon",
        "STAGE3_MOE_SAVE_INTERVAL": "1000000",
        "STAGE3_MOE_LOG_ROOT": str(log_root),
        "STAGE3_MOE_EVAL_INTERVAL": os.environ.get("SWEEP_EVAL_INTERVAL", "1000"),
        "STAGE3_MOE_SEED": os.environ.get("SWEEP_SEED", "1234"),
        "STAGE3_MOE_RUN_SUFFIX": tag,
        # Keep every byte this run writes on the pod's own disk; the shared volumes are other
        # tenants' playground and the corpus index must never land next to the corpus itself.
        "STAGE3_MOE_CKPT_ROOT": f"/tmp/ckpt-{tag}",
        "STAGE3_MOE_DATA_CACHE_PATH": "/tmp/data-cache",
    })
    print("SWEEP_CONFIG " + json.dumps({
        "tag": tag, "base_lr": BASE_LR, "adam_scale": adam, "muon_scale": muon,
        "adamw_lr": lr, "muon_lr": BASE_LR * muon,
        "muon_scale_env": muon / adam,
    }, sort_keys=True), flush=True)
    mode = os.environ.get("SWEEP_MODE", "full")
    print(f"SWEEP_LAUNCHER_MODE={mode}", flush=True)
    code = subprocess.call(
        ["bash", "scripts/run_stage3_moe_pretrain.sh", "muon_bf16_state_fp32", mode], env=env)
    logs = sorted(log_root.rglob("train-*.log"), key=lambda path: path.stat().st_mtime)
    train_log = logs[-1] if logs else None
    iterations, validations, scale_report = [], [], []
    if train_log:
        text = train_log.read_text(errors="replace")
        for line in text.splitlines():
            if re.search(r"iteration\s+\d+/", line) and "lm loss" in line:
                iterations.append(line.strip()[-400:])
            elif "MUON_LR_SCALE_APPLIED" in line:
                scale_report.append(line.strip())
            elif "validation loss at iteration" in line:
                validations.append(line.strip()[-400:])
    expected_scale = muon / adam
    if abs(expected_scale - 1.0) > 1e-12 and not scale_report:
        # The Muon optimizer never reported the multiplier: the sweep would silently train with the
        # AdamW multiplier on the Muon groups too. Treat as invalid rather than measuring the wrong thing.
        print("SWEEP_INVALID muon_scale_missing expected=" + repr(expected_scale), flush=True)
    print("SWEEP_RESULT " + json.dumps({
        "tag": tag, "exit": code, "train_log": str(train_log) if train_log else None,
        "last_iterations": iterations[-3:], "validations": validations[-12:],
        "muon_scale_report": scale_report[:2],
        "adamw_lr": lr, "muon_lr": BASE_LR * muon,
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
