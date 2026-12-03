"""Driver for the extended (32,768-block) FineWeb-Edu validation eval -- 2026-12-03.

Protocol (colleague's file, /workspace-SR006.nfs3/dimativator/fineweb-validation-32768-20261125):
  32,768 independent 1,025-token GPT-2 blocks = 33,587,200 tokens = 67,174,400 bytes uint16;
  the first 1,024 blocks are the original validation in its original order, the remaining
  31,744 are 248 deterministically selected groups of 128 blocks, also laid out consecutively;
  a prefix N in {1024, 2048, 4096, 8192, 16384, 32768} is the mean loss over the first N blocks.

Modes (EXT_EVAL_MODE, or argv[1]):
  probe            verify the block file against manifest.json, compare its first blocks with
                   the development token stream used by eval-full-dev, and report volumes,
                   HF prefix contents and the runtime image. No GPU work.
  eval <tag>       fetch that checkpoint's weights-only export from HF, verify it before use,
                   stage it as an MCore checkpoint directory, run the launcher mode
                   eval-ext-blocks (stage3_moe/ext_block_eval.py), and publish the metrics JSON.

Nothing here changes the model, the data or the metric: the checkpoint is loaded by MCore's
own setup_model_and_optimizer with --no-load-optim --no-load-rng, and the loss is MCore's own
compute_language_model_loss. Checkpoints are never re-uploaded; only metrics JSON is written.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

HF_REPO = "AverageMetaheuristicsEnjoyer/hmoe-stage3-checkpoints"
EXPECTED_BLOCKS = 32768
BLOCK_LEN = 1025
EXPECTED_BYTES = EXPECTED_BLOCKS * BLOCK_LEN * 2
BLOCKS_PATH = os.environ.get(
    "EXT_EVAL_BLOCKS",
    "/workspace-SR006.nfs3/dimativator/fineweb-validation-32768-20261125/validation.uint16",
)
PREFIXES = [1024, 2048, 4096, 8192, 16384, 32768]
ITERATION = 17242

# weights-only exports: 2,058,807,512 B each (REPORT-fullrun-016.md). The October control is the
# archived single-file endpoint that baseline-eval-030 re-evaluated (same repo, stage4/).
CHECKPOINTS = {
    "lm5r50ec": {
        "kind": "dir",
        "prefix": "fullrun-016/lm5r50ec/final-17242-weights",
        "bytes": 2058807512,
        "label": "EnergyCal R50 (lm5r50ec) -- fullrun-016 from-scratch endpoint, iteration 17242",
    },
    "lmlinrevr50": {
        "kind": "dir",
        "prefix": "fullrun-016/lmlinrevr50/final-17242-weights",
        "bytes": 2058807512,
        "label": "lmlinrev R50 (lmlinrevr50) -- fullrun-016 from-scratch endpoint, iteration 17242",
    },
    "lm3block": {
        "kind": "dir",
        "prefix": "fullrun-016/lm3block/final-17242-weights",
        "bytes": 2058807448,  # 64 B smaller than the other two exports (HF listing, 2026-12-03)
        "label": "3-block R50 (lm3block) -- fullrun-016 from-scratch endpoint, iteration 17242",
    },
    "october-r50": {
        "kind": "file",
        "filename": "stage4/muon-ctrl-lm5r50-iter0017242-model.pt",
        "bytes": 2058827231,
        "sha256": "a90d286c10aac5ce91769f789b6c48c6a9f1d284356ddb4fd340844714fa6ab0",
        "label": "October plain R50 control (muon-ctrl-lm5r50) -- the endpoint baseline-eval-030 re-evaluated",
    },
}
# Published eval-full-dev numbers (same evaluator, 3,906 x 2,048-token development sequences,
# 7,999,488 valid tokens) used only as the sanity reference in the notes.
FULL_DEV_REFERENCE = {"october-r50": 2.619291, "lm5r50ec": 2.622853,
                      "lmlinrevr50": 2.643845, "lm3block": 2.622100}

# Stage-3 1C arms (docs/stage3-1c-results.md). Checkpoints are already on the shared volumes, so
# nothing is fetched from HF. Each arm is scored in the compute mode it was TRAINED in -- bf16 for
# the mb=4 arms, FP8 GEMM for the two mb=16 fp8gemm arms -- because a mode switch would measure a
# precision artefact rather than the arm. The optimizer-state flag follows the arm name
# (_state_fp8/_state_fp32); it cannot affect a model-only load but keeps the config identical.
# "val"/"test" are the report's own iteration-17242 numbers and serve as the sanity anchors.
_MB4_ROOT = "/workspace-SR006.nfs2/hmoe-checkpoints/stage3-1c-mb4/1c"
_TRUNK_ROOT = "/workspace-SR006.nfs3/hmoe-checkpoints/stage3/trunk"
LOCAL_CHECKPOINTS = {
    "1c-muon-bf16-sfp32": {
        "hf_prefix": "1c-mb4/muon_bf16_state_fp32/iter_0017242", "bytes": 10708281947,
        "root": _MB4_ROOT, "arm": "muon_bf16_state_fp32", "micro_batch": 4,
        "val": 2.650184, "test": 2.634595,
        "label": "1C Muon, bf16 GEMM, FP32 optimizer state, mb=4",
    },
    "1c-muon-bf16-sfp8": {
        "hf_prefix": "1c-mb4/muon_bf16_state_fp8/iter_0017242", "bytes": 7358584467,
        "root": _MB4_ROOT, "arm": "muon_bf16_state_fp8", "micro_batch": 4,
        "val": 2.648571, "test": 2.632795,
        "label": "1C Muon, bf16 GEMM, FP8 optimizer state, mb=4",
    },
    "1c-adamw-bf16-sfp32": {
        "hf_prefix": "1c-mb4/adamw_bf16_state_fp32/iter_0017242", "bytes": 14408396319,
        "root": _MB4_ROOT, "arm": "adamw_bf16_state_fp32", "micro_batch": 4,
        "val": 2.675462, "test": 2.659013,
        "label": "1C AdamW, bf16 GEMM, FP32 optimizer state, mb=4",
    },
    "1c-adamw-bf16-sfp8": {
        "hf_prefix": "1c-mb4/adamw_bf16_state_fp8/iter_0017242", "bytes": 8432352363,
        "root": _MB4_ROOT, "arm": "adamw_bf16_state_fp8", "micro_batch": 4,
        "val": 2.694214, "test": 2.677219,
        "label": "1C AdamW, bf16 GEMM, FP8 optimizer state, mb=4",
    },
    "1c-muon-fp8gemm-sfp32": {
        "hf_prefix": "1c-mb16/muon_fp8gemm_state_fp32/iter_0017242", "bytes": 10708622491,
        "root": _TRUNK_ROOT, "arm": "muon_fp8gemm_state_fp32", "micro_batch": 16,
        "val": 2.682054, "test": 2.666146,
        "label": "1C Muon, FP8 GEMM (hybrid/delayed), FP32 optimizer state, mb=16",
    },
    "1c-adamw-fp8gemm-sfp32": {
        "hf_prefix": "1c-mb16/adamw_fp8gemm_state_fp32/iter_0017242", "bytes": 14408736287,
        "root": _TRUNK_ROOT, "arm": "adamw_fp8gemm_state_fp32", "micro_batch": 16,
        "val": 2.724416, "test": 2.706251,
        "label": "1C AdamW, FP8 GEMM (hybrid/delayed), FP32 optimizer state, mb=16",
    },
}


def log(message):
    print(message, flush=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def out_root():
    """Durable-enough place for the metrics JSON; NFS first, home second."""
    candidates = [
        os.environ.get("EXT_EVAL_OUT_ROOT", "/workspace-SR006.nfs3/hmoe-lionmoe-20261203-ext-eval"),
        str(Path.home() / "hmoe-ext-eval"),
    ]
    for candidate in candidates:
        try:
            Path(candidate).mkdir(parents=True, exist_ok=True)
            probe = Path(candidate) / ".write-test"
            probe.write_text("ok")
            probe.unlink()
            return Path(candidate)
        except OSError as error:
            log("EXT_EVAL_OUT_ROOT_UNAVAILABLE %s (%s)" % (candidate, error))
    raise RuntimeError("no writable output root")


def upload_diag(name, path):
    """Publish a small artifact to the HF repo's diag/ prefix.

    The Cloud.ru gateway log API has a 1,000-calls/day account quota and returns 429 when it is
    spent (as it is today), so the job's own stdout is not a reliable place to leave evidence.
    Metrics JSON is a few kB; nothing large or weight-bearing is uploaded and no checkpoint is
    touched. Failures here never fail the run -- the local copy stays authoritative.
    """
    token = os.environ.get("HF_TOKEN")
    if not token or os.environ.get("EXT_EVAL_NO_HF_UPLOAD") == "1":
        log("EXT_EVAL_HF_UPLOAD_SKIPPED %s (no token or disabled)" % name)
        return None
    try:
        try:
            from huggingface_hub import HfApi
        except ImportError:
            # The torch28 image (the 1C arms' own environment) does not ship the hub client.
            ensure_hub()
            from huggingface_hub import HfApi

        absolute = Path(path).resolve()
        HfApi(token=token).upload_file(
            path_or_fileobj=str(absolute),
            path_in_repo="diag/ext-eval-32768/%s" % name,
            repo_id=HF_REPO,
            repo_type="model",
            commit_message="ext-eval-32768 artifact %s" % name,
        )
        log("EXT_EVAL_HF_UPLOADED diag/ext-eval-32768/%s bytes=%d"
            % (name, absolute.stat().st_size))
        return "diag/ext-eval-32768/%s" % name
    except Exception as error:
        log("EXT_EVAL_HF_UPLOAD_FAILED %s: %s" % (name, error))
        return None


def read_manifest(path):
    path = Path(path)
    if not path.is_file():
        return None, "missing"
    try:
        return json.loads(path.read_text()), "parsed"
    except Exception as error:  # keep the raw text, it is still evidence
        return {"raw": path.read_text()[:4000]}, "unparsed: %s" % error


def check_blocks(path, manifest):
    """Size/shape checks that must pass before any loss is reported."""
    path = Path(path)
    info = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return info, False
    stat = path.stat()
    info.update({"bytes": stat.st_size, "expected_bytes": EXPECTED_BYTES,
                 "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                 "sha256": sha256(path)})
    size = stat.st_size
    checks = {"bytes": size == EXPECTED_BYTES}
    if isinstance(manifest, dict):
        declared_blocks = None
        for key in ("blocks", "n_blocks", "num_blocks", "block_count"):
            if key in manifest:
                declared_blocks = manifest[key]
                break
        if declared_blocks is not None:
            checks["manifest_blocks"] = int(declared_blocks) == EXPECTED_BLOCKS
            info["manifest_blocks"] = declared_blocks
        for key in ("block_len", "block_length", "block_size"):
            if key in manifest:
                checks["manifest_block_len"] = int(manifest[key]) == BLOCK_LEN
                info["manifest_block_len"] = manifest[key]
        for key in ("bytes", "file_bytes", "size_bytes", "total_bytes"):
            if key in manifest:
                checks["manifest_bytes"] = int(manifest[key]) == EXPECTED_BYTES
                info["manifest_bytes_declared"] = manifest[key]
        for key in ("tokens", "num_tokens", "total_tokens"):
            if key in manifest:
                checks["manifest_tokens"] = int(manifest[key]) == EXPECTED_BLOCKS * BLOCK_LEN
                info["manifest_tokens"] = manifest[key]
        for key in ("sha256", "file_sha256", "digest"):
            if isinstance(manifest.get(key), str) and len(manifest[key]) == 64:
                checks["manifest_sha256"] = manifest[key].lower() == info["sha256"]
                info["manifest_sha256"] = manifest[key]
    info["checks"] = checks
    return info, all(checks.values())


def token_stream_probe():
    """Compare the block file with the development .bin that eval-full-dev consumed."""
    import numpy as np

    out = {}
    data_root = Path(os.environ.get("STAGE3_MOE_DATA_ROOT",
                                    "/home/jovyan/data/fineweb-edu-gpt2-megatron/data"))
    out["data_root"] = str(data_root)
    if not data_root.is_dir():
        out["data_root_present"] = False
        return out
    out["data_root_present"] = True
    out["entries"] = sorted(path.name for path in data_root.iterdir())[:40]
    dev = data_root / "development.bin"
    if not dev.is_file():
        out["development_bin"] = "missing"
        return out
    info = {"path": str(dev), "bytes": dev.stat().st_size}
    out["development_bin"] = info
    block = np.memmap(os.environ.get("EXT_EVAL_BLOCKS", BLOCKS_PATH), dtype=np.uint16,
                      mode="r", shape=(EXPECTED_BLOCKS, BLOCK_LEN))
    dev_tokens = np.memmap(dev, dtype=np.uint16, mode="r")
    span = min(len(dev_tokens), BLOCK_LEN)
    same = int(np.array_equal(np.asarray(block[0][:span]), np.asarray(dev_tokens[:span])))
    # Longest common prefix of the two streams (bounded scan).
    limit = min(len(dev_tokens), EXPECTED_BLOCKS * BLOCK_LEN)
    flat = np.asarray(block).reshape(-1)[:limit]
    reference = np.asarray(dev_tokens[:limit])
    mismatch = np.flatnonzero(flat != reference)
    info["first_block_matches_dev"] = bool(same)
    info["first_token_of_block0"] = int(block[0][0])
    info["dev_first_tokens"] = [int(value) for value in np.asarray(dev_tokens[:16])]
    info["block0_first_tokens"] = [int(value) for value in np.asarray(block[0][:16])]
    info["longest_common_prefix_tokens"] = int(mismatch[0]) if mismatch.size else int(limit)
    info["compared_tokens"] = int(limit)
    out["comparison"] = info
    return out


def volumes():
    out = {}
    for path in ("/tmp", str(Path.home()), "/workspace-SR006.nfs3", "/workspace-SR006.nfs2"):
        if not Path(path).is_dir():
            out[path] = "missing"
            continue
        try:
            usage = shutil.disk_usage(path)
            out[path] = {"total_gb": round(usage.total / 2**30, 1),
                         "free_gb": round(usage.free / 2**30, 1)}
        except OSError as error:
            out[path] = "error: %s" % error
    return out


def hf_listing():
    import huggingface_hub as hub

    token = os.environ.get("HF_TOKEN")
    api = hub.HfApi(token=token)
    info = api.model_info(HF_REPO)
    listing = {"repo": HF_REPO, "repo_sha": getattr(info, "sha", None)}
    entries = {}
    for tag, spec in CHECKPOINTS.items():
        if spec["kind"] == "dir":
            files = []
            for item in api.list_repo_tree(HF_REPO, path_in_repo=spec["prefix"], recursive=True,
                                           repo_type="model"):
                size = getattr(item, "size", None)
                if size is not None:
                    files.append({"path": item.path, "size": size})
            entries[tag] = {"prefix": spec["prefix"], "files": files}
        else:
            entries[tag] = {"file": spec["filename"]}
    listing["checkpoints"] = entries
    listing["env"] = {
        "HF_HUB_VERSION": hub.__version__,
        "EXT_EVAL_BLOCKS": BLOCKS_PATH,
    }
    return listing


def preflight():
    """Static checks of the three files this driver and the launcher will execute."""
    import py_compile

    out = {}
    for name in ("stage3_moe/ext_block_eval.py", "scripts/lionmoe_ext_eval_32768.py",
                 "stage3_moe/pretrain_gpt.py"):
        try:
            py_compile.compile(str(ROOT / name), doraise=True)
            out[name] = "compile ok"
        except Exception as error:
            out[name] = "%s: %s" % (type(error).__name__, error)
    syntax = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "run_stage3_moe_pretrain.sh")],
                            capture_output=True, text=True)
    out["scripts/run_stage3_moe_pretrain.sh"] = (
        "bash -n ok" if syntax.returncode == 0 else "bash -n failed: " + syntax.stderr[-800:])
    syntax = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "ext_eval_32768.sh")],
                            capture_output=True, text=True)
    out["scripts/ext_eval_32768.sh"] = (
        "bash -n ok" if syntax.returncode == 0 else "bash -n failed: " + syntax.stderr[-800:])
    out["ok"] = all(value.startswith(("compile ok", "bash -n ok")) for value in out.values()
                    if isinstance(value, str))
    return out


def probe():
    started = time.monotonic()
    result = {"mode": "probe", "utc": utc_now(), "blocks_path": BLOCKS_PATH}
    result["preflight"] = preflight()
    manifest, status = read_manifest(Path(BLOCKS_PATH).parent / "manifest.json")
    result["manifest_status"] = status
    result["manifest"] = manifest
    info, ok = check_blocks(BLOCKS_PATH, manifest)
    result["file"] = info
    result["file_ok"] = ok
    try:
        result["token_stream"] = token_stream_probe()
    except Exception:
        result["token_stream"] = {"error": traceback.format_exc()[-3000:]}
    result["volumes"] = volumes()
    nvidia = shutil.which("nvidia-smi")
    gpu = "no nvidia-smi (cpu node)"
    if nvidia:
        try:
            gpu = subprocess.run(
                [nvidia, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=60).stdout.strip() or gpu
        except Exception as error:
            gpu = "nvidia-smi failed: %s" % error
    result["runtime"] = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "gpu": gpu,
        "cwd": os.getcwd(),
        "argv": sys.argv,
    }
    try:
        result["hf"] = hf_listing()
    except Exception:
        result["hf"] = {"error": traceback.format_exc()[-3000:]}
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    try:
        probe_path = out_root() / "probe.json"
    except Exception as error:
        log("EXT_EVAL_OUT_ROOT_FAILED %s (falling back to /tmp)" % error)
        probe_path = Path("/tmp/ext-eval-probe.json")
    write_json(probe_path, result)
    result["hf_artifact"] = upload_diag("probe.json", probe_path)
    log("EXT_EVAL_PROBE_RESULT " + json.dumps(
        {"preflight": result["preflight"], "file_ok": result["file_ok"], "manifest_status": status,
         "bytes": result["file"].get("bytes"), "sha256": result["file"].get("sha256"),
         "checks": result["file"].get("checks"),
         "token_stream": (result.get("token_stream") or {}).get("comparison")}, sort_keys=True))
    log("EXT_EVAL_PROBE_DONE")
    return result


def probe_local():
    """Find where the 1C endpoints actually are: the arm directories exist but may be rotated.

    Read-only listing of the two checkpoint roots plus, for every registered arm, the arm
    directory, its pointer files (latest_checkpointed_iteration.txt,
    latest_wandb_artifact_path.txt) and any iter_*/mp_rank_*/model_optim_rng.pt beneath it.
    """
    started = time.monotonic()
    result = {"mode": "probe-local", "utc": utc_now(), "checkpoints": {}, "roots": {},
              "environment": environment_record()}
    for root in ("/workspace-SR006.nfs2/hmoe-checkpoints/stage3-1c-mb4",
                 "/workspace-SR006.nfs3/hmoe-checkpoints/stage3/trunk",
                 "/workspace-SR006.nfs2/hmoe-checkpoints",
                 "/workspace-SR006.nfs3/hmoe-checkpoints"):
        entry = {"exists": Path(root).is_dir()}
        if entry["exists"]:
            try:
                entry["entries"] = sorted(path.name for path in Path(root).iterdir())[:40]
            except OSError as error:
                entry["entries"] = "error: %s" % error
        result["roots"][root] = entry
    for tag, spec in LOCAL_CHECKPOINTS.items():
        arm_dir = Path(spec["root"]) / spec["arm"]
        info = {"arm_dir": str(arm_dir), "exists": arm_dir.is_dir()}
        if arm_dir.is_dir():
            info["entries"] = sorted(path.name for path in arm_dir.iterdir())[:60]
            for name in ("latest_checkpointed_iteration.txt", "latest_wandb_artifact_path.txt"):
                pointer = arm_dir / name
                if pointer.is_file():
                    info[name] = pointer.read_text(errors="replace")[:300]
            found = []
            for pattern in ("iter_*/mp_rank_*/model_optim_rng.pt", "iter_*/model_optim_rng.pt",
                            "*/mp_rank_*/model_optim_rng.pt", "mp_rank_*/model_optim_rng.pt"):
                for path in arm_dir.glob(pattern):
                    found.append({"path": str(path), "bytes": path.stat().st_size})
            info["weights_found"] = found[:10]
        result["checkpoints"][tag] = info
    # Any iteration directory under the two checkpoint roots, three levels deep.
    scanned = {}
    for root in ("/workspace-SR006.nfs2/hmoe-checkpoints", "/workspace-SR006.nfs3/hmoe-checkpoints"):
        hits = []
        base = Path(root)
        if not base.is_dir():
            scanned[root] = "missing"
            continue
        for depth_one in sorted(base.iterdir()):
            if not depth_one.is_dir():
                continue
            for depth_two in sorted(depth_one.iterdir()):
                if not depth_two.is_dir():
                    continue
                for depth_three in sorted(depth_two.iterdir()):
                    if depth_three.is_dir() and depth_three.name.startswith("iter_"):
                        hits.append(str(depth_three))
                if depth_two.name.startswith("iter_"):
                    hits.append(str(depth_two))
                if len(hits) >= 400:
                    break
        scanned[root] = hits[:400]
    result["iter_dirs"] = scanned
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    try:
        path = out_root() / "probe-local.json"
    except Exception:
        path = Path("/tmp/ext-eval-probe-local.json")
    write_json(path, result)
    result["hf_artifact"] = upload_diag("probe-local.json", path)
    log("EXT_EVAL_PROBE_LOCAL_RESULT " + json.dumps(
        {tag: {key: info.get(key) for key in ("exists", "entries", "weights_found",
                                              "latest_checkpointed_iteration.txt")}
         for tag, info in result["checkpoints"].items()}, sort_keys=True))
    return result


def ensure_hub():
    import huggingface_hub as hub

    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    except ImportError:
        os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    return hub


def fetch_checkpoint(tag, destination):
    """Download + verify the weights-only export. Returns a description dict."""
    spec = CHECKPOINTS[tag]
    hub = ensure_hub()
    token = os.environ.get("HF_TOKEN")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if spec["kind"] == "dir":
        api = hub.HfApi(token=token)
        files = []
        for item in api.list_repo_tree(HF_REPO, path_in_repo=spec["prefix"], recursive=True,
                                       repo_type="model"):
            if getattr(item, "size", None) is not None:
                files.append(item.path)
        if not files:
            raise RuntimeError("no files under HF prefix %s" % spec["prefix"])
        downloaded = {}
        for remote in files:
            local = hub.hf_hub_download(repo_id=HF_REPO, filename=remote, repo_type="model",
                                        local_dir=str(destination / "_hf"), token=token)
            local = Path(local)
            size = local.stat().st_size
            downloaded[remote] = {"path": str(local), "bytes": size, "sha256": sha256(local)}
            log("EXT_EVAL_HF_FETCHED %s bytes=%d" % (remote, size))
        weight_files = [path for path in downloaded if path.endswith("model_optim_rng.pt")]
        if len(weight_files) != 1:
            raise RuntimeError("expected exactly one model_optim_rng.pt, got %r" % (weight_files,))
        weights = downloaded[weight_files[0]]
        if spec.get("bytes") and weights["bytes"] != spec["bytes"]:
            raise RuntimeError("weights size %d != expected %d" % (weights["bytes"], spec["bytes"]))
        # The archive's own per-prefix manifest is authoritative: verify every uploaded file
        # against the bytes and SHA256 recorded when it was written.
        archive_manifest = None
        manifest_key = [path for path in downloaded if path.endswith("checkpoint-manifest.json")]
        if manifest_key:
            archive_manifest = json.loads(Path(downloaded[manifest_key[0]]["path"]).read_text())
            verified = []
            for item in archive_manifest.get("files", []):
                relative = item["relative_path"]
                match = [path for path in downloaded if path.endswith("/" + relative) or path == relative]
                if not match:
                    raise RuntimeError("archive manifest lists %s, not present in the prefix" % relative)
                local = downloaded[match[0]]
                if local["bytes"] != item["bytes"] or local["sha256"] != item["sha256"]:
                    raise RuntimeError(
                        "archive manifest mismatch for %s: %d/%s != %d/%s"
                        % (relative, local["bytes"], local["sha256"], item["bytes"], item["sha256"]))
                verified.append(relative)
            log("EXT_EVAL_ARCHIVE_MANIFEST_VERIFIED files=%r" % (sorted(verified),))
        return {"kind": "dir", "files": downloaded, "weights": weights,
                "archive_manifest": archive_manifest,
                "seconds": round(time.monotonic() - started, 1)}
    path = hub.hf_hub_download(repo_id=HF_REPO, filename=spec["filename"], repo_type="model",
                               local_dir=str(destination / "_hf"), token=token)
    path = Path(path)
    size = path.stat().st_size
    digest = sha256(path)
    if size != spec["bytes"] or digest != spec["sha256"]:
        raise RuntimeError("October endpoint identity mismatch: bytes=%d sha=%s" % (size, digest))
    log("EXT_EVAL_HF_FETCHED %s bytes=%d sha=%s" % (spec["filename"], size, digest))
    return {"kind": "file", "files": {spec["filename"]: {"path": str(path), "bytes": size,
                                                        "sha256": digest}},
            "weights": {"path": str(path), "bytes": size, "sha256": digest},
            "seconds": round(time.monotonic() - started, 1)}


def stage_checkpoint(tag, fetched, work):
    """Lay the export out as the MCore checkpoint directory the launcher loads."""
    load = Path(work) / "eval-load"
    target = load / ("iter_%07d" % ITERATION) / "mp_rank_00" / "model_optim_rng.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    source = Path(fetched["weights"]["path"])
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
    (load / "latest_checkpointed_iteration.txt").write_text("%d\n" % ITERATION)
    write_json(load / "EVAL-ONLY-NOT-RESUMABLE.json",
               {"staged_from": str(source), "iteration": ITERATION,
                "weights_only": True, "resumable": False,
                "loader_argv": "--load <dir> --no-load-optim --no-load-rng"})
    return load


def environment_record():
    """Image, framework and TE versions as seen from inside the job's own container.

    The compute mode is part of the arm definition here (bf16 vs FP8 GEMM), and FP8 numerics
    depend on the Transformer Engine build, so the artifact has to carry the environment it was
    produced in rather than only the arm name.
    """
    record = {"mlsub_image": os.environ.get("MLSUB_IMAGE"), "python": sys.version.split()[0]}
    try:
        import torch

        record["torch"] = torch.__version__
        record["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            record["gpu"] = torch.cuda.get_device_name(0)
    except Exception as error:
        record["torch"] = "import failed: %s" % error
    # Read the versions from the installed distributions, not from an import: importing
    # transformer_engine in the driver fails on "cudart shared object not found" because the
    # launcher, not the driver, sets LD_LIBRARY_PATH. Distribution metadata needs no CUDA.
    import importlib.metadata as metadata

    for key, distributions in (("transformer_engine", ("transformer_engine", "transformer-engine")),
                               ("megatron_core", ("megatron-core", "megatron_core"))):
        record[key] = None
        for distribution in distributions:
            try:
                record[key] = metadata.version(distribution)
                break
            except Exception:
                continue
        if record[key] is None:
            record[key] = "distribution metadata not found"
    return record


def fetch_hf_iter(tag, entry, work):
    """Fetch one archived full-state iteration from HF (the NFS copies were rotated away)."""
    hub = ensure_hub()
    token = os.environ.get("HF_TOKEN")
    remote = entry["hf_prefix"] + "/mp_rank_00/model_optim_rng.pt"
    started = time.monotonic()
    path = hub.hf_hub_download(repo_id=HF_REPO, filename=remote, repo_type="model",
                               local_dir=str(Path(work) / "hf"), token=token)
    path = Path(path)
    size = path.stat().st_size
    if entry.get("bytes") and size != entry["bytes"]:
        raise RuntimeError("archived %s is %d bytes, expected %d" % (remote, size, entry["bytes"]))
    log("EXT_EVAL_HF_ITER_FETCHED %s bytes=%d seconds=%.1f"
        % (remote, size, time.monotonic() - started))
    return {"kind": "hf-iter",
            "weights": {"path": str(path), "bytes": size, "sha256": None},
            "seconds": round(time.monotonic() - started, 1)}


def stage_local(tag, entry, work):
    """Point MCore at the arm's own checkpoint on the shared volume, without copying 12 GB."""
    iteration = int(entry.get("iteration", ITERATION))
    source_root = Path(entry["root"]) / entry["arm"]
    iter_dir = source_root / ("iter_%07d" % iteration)
    candidates = [iter_dir / "mp_rank_00" / "model_optim_rng.pt",
                  iter_dir / "model_optim_rng.pt"]
    weights = next((candidate for candidate in candidates if candidate.is_file()), None)
    if weights is None:
        listing = {}
        for base in (source_root, iter_dir):
            try:
                listing[str(base)] = sorted(path.name for path in base.iterdir())[:40]
            except OSError as error:
                listing[str(base)] = "error: %s" % error
        raise RuntimeError("checkpoint not found for %s; listing=%s" % (tag, json.dumps(listing)))
    stat = weights.stat()
    load = Path(work) / "eval-load"
    target = load / ("iter_%07d" % iteration) / "mp_rank_00" / "model_optim_rng.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    os.symlink(str(weights.resolve()), target)
    (load / "latest_checkpointed_iteration.txt").write_text(str(iteration) + chr(10))
    write_json(load / "EVAL-ONLY-NOT-RESUMABLE.json",
               {"staged_from": str(weights), "symlinked": True, "iteration": iteration,
                "weights_only": False, "resumable": False,
                "loader_argv": "--load <dir> --no-load-optim --no-load-rng"})
    log("EXT_EVAL_LOCAL_STAGE %s -> %s bytes=%d mtime=%s"
        % (weights, target, stat.st_size,
           datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()))
    return load, {"weights": {"path": str(weights), "bytes": stat.st_size, "sha256": None},
                  "kind": "local",
                  "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                  "seconds": 0.0}


def run_launcher(tag, spec_path, work, timeout, arm="muon_bf16_state_fp32", micro_override=None):
    # One GPU is enough (the loop is a batch-of-one forward pass); two GPUs only make sense when
    # the 1-GPU flavor is starved. MCore requires global_batch % (micro_batch * dp) == 0, and the
    # launcher pins global_batch to 208, so the micro batch has to follow the rank count.
    nproc = int(os.environ.get("EXT_EVAL_NPROC", "1"))
    if micro_override:
        micro = int(micro_override)
    else:
        micro = int(os.environ.get("EXT_EVAL_MICRO_BATCH", str(max(1, 16 // nproc))))
    if 208 % (micro * nproc) != 0:
        raise RuntimeError("micro_batch %d x dp %d does not divide the global batch 208"
                           % (micro, nproc))
    env = os.environ.copy()
    env.update({
        "STAGE3_MOE_NPROC": str(nproc),
        "STAGE3_MOE_MICRO_BATCH": str(micro),
        "STAGE3_MOE_EVAL_LOAD": str(Path(work) / "eval-load"),
        "STAGE3_MOE_EXT_BLOCK_EVAL": str(spec_path),
        "STAGE3_MOE_CKPT_ROOT": str(Path(work) / "ckpt"),
        "STAGE3_MOE_LOG_ROOT": str(Path(work) / "logs"),
        "STAGE3_MOE_EVAL_INTERVAL": "1000000",
        "STAGE3_MOE_LOG_INTERVAL": "1",
        "STAGE3_MOE_GPU_CLEAN_BEFORE": "0",
        "STAGE3_MOE_GPU_CLEAN_DURING": "0",
        "STAGE3_MOE_GPU_CLEAN_AFTER": "0",
        "WANDB_MODE": "offline",
    })
    # The arm name selects the arm's own compute mode inside the launcher: the bf16 arms run
    # plain bf16 GEMM, the two fp8gemm arms get --fp8-format hybrid --fp8-recipe delayed, and the
    # _state_fp8/_state_fp32 suffix sets the optimizer-state flag the report used.
    command = ["bash", str(ROOT / "scripts" / "run_stage3_moe_pretrain.sh"), arm, "eval-ext-blocks"]
    log_path = Path(work) / ("launcher-%s.log" % tag)
    started = time.monotonic()
    log("EXT_EVAL_LAUNCH nproc=%d micro_batch=%d %s" % (nproc, micro, " ".join(command)))
    with log_path.open("w") as stream:
        process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                if time.monotonic() - started > timeout:
                    process.kill()
                    raise RuntimeError("launcher exceeded %ds" % timeout)
        finally:
            process.stdout.close()
            code = process.wait()
    return {"exit_code": code, "log": str(log_path),
            "seconds": round(time.monotonic() - started, 1)}


def evaluate(tag, repeat=False):
    local = tag in LOCAL_CHECKPOINTS
    if not local and tag not in CHECKPOINTS:
        raise SystemExit("unknown checkpoint tag %r (known: %s)"
                         % (tag, sorted(list(CHECKPOINTS) + list(LOCAL_CHECKPOINTS))))
    spec = LOCAL_CHECKPOINTS[tag] if local else CHECKPOINTS[tag]
    arm = spec.get("arm", "muon_bf16_state_fp32")
    micro = spec.get("micro_batch") if local else None
    name = tag + ("-repeat" if repeat else "")
    if os.environ.get("EXT_EVAL_DIAGNOSTICS", "0") == "1":
        # A diagnostics pass scores eight blocks, not the file: keep it out of the real artifact.
        name += "-diagnostics"
    work = Path(os.environ.get("EXT_EVAL_TMP_ROOT", "/tmp")) / ("hmoe-ext-eval-" + name)
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    summary = {"mode": "eval", "tag": tag, "run_name": name, "started_utc": utc_now(),
               "checkpoint": {"source": "local" if local else "hf",
                              "arm": arm if local else None,
                              "micro_batch": micro,
                              "label": spec["label"],
                              "prefix": spec.get("prefix") or spec.get("filename") or spec.get("arm"),
                              "iteration": ITERATION}}
    if local:
        summary["checkpoint"]["root"] = spec["root"]
        summary["checkpoint"]["reported_val_17242"] = spec.get("val")
        summary["checkpoint"]["reported_test_17242"] = spec.get("test")

    # Cheap preflight: a module-level syntax error in the code the launcher will import must be
    # caught here, not after a GPU allocation (it already cost one round of six jobs, 2026-12-03).
    checks = preflight()
    summary["preflight"] = checks
    if not checks["ok"]:
        summary["status"] = "blocked: preflight failed"
        log("EXT_EVAL_PREFLIGHT_FAILED " + json.dumps(checks, sort_keys=True))
        return 1

    manifest, status = read_manifest(Path(BLOCKS_PATH).parent / "manifest.json")
    info, ok = check_blocks(BLOCKS_PATH, manifest)
    summary["data"] = {"manifest_status": status, "file": info, "file_ok": ok}
    if not ok:
        summary["status"] = "blocked: block file failed its size/shape check"
        write_json(out_root() / ("%s-summary.json" % name), summary)
        log("EXT_EVAL_BLOCKED " + json.dumps(summary["data"]["file"].get("checks"), sort_keys=True))
        return 1

    if local and spec.get("hf_prefix"):
        # The on-volume iteration trees are gone (2026-12-03: the arm dirs hold only their
        # pointer files), so the same archived iteration is fetched from HF instead.
        fetched = fetch_hf_iter(tag, spec, work)
        load = stage_checkpoint(tag, fetched, work)
    elif local:
        load, fetched = stage_local(tag, spec, work)
    else:
        fetched = fetch_checkpoint(tag, work / "hf")
        load = stage_checkpoint(tag, fetched, work)
    summary["fetch"] = {key: fetched[key] for key in ("kind", "weights", "seconds")}
    if fetched.get("mtime"):
        summary["fetch"]["mtime"] = fetched["mtime"]
    if fetched.get("archive_manifest"):
        summary["fetch"]["archive_manifest_verified"] = True
        summary["fetch"]["archive_manifest"] = fetched["archive_manifest"]
    summary["staged_load_dir"] = str(load)

    spec_payload = {
        "spec_version": 1,
        "tag": name,
        "label": spec["label"],
        "hf_repo": None if local else HF_REPO,
        "hf_prefix": None if local else (spec.get("prefix") or spec.get("filename")),
        "arm": arm if local else None,
        "micro_batch": micro,
        "iteration": ITERATION,
        "staged_dir": str(load),
        "weights_sha256": fetched["weights"]["sha256"],
        "weights_bytes": fetched["weights"]["bytes"],
        "blocks_path": BLOCKS_PATH,
        "block_len": BLOCK_LEN,
        "n_blocks": EXPECTED_BLOCKS,
        "prefixes": PREFIXES,
        "progress_every": int(os.environ.get("EXT_EVAL_PROGRESS_EVERY", "1024")),
        # Independent re-derivation of a few block losses (forward + F.cross_entropy, fp32)
        # cross-checked against the MCore loss path; see stage3_moe/ext_block_eval.py.
        "independent_check_blocks": int(os.environ.get("EXT_EVAL_CHECK_BLOCKS", "8")),
        "independent_check_tolerance": float(os.environ.get("EXT_EVAL_CHECK_TOL", "1e-4")),
        # Settle a numerical question (loss math vs forward repeatability) without the full pass.
        "diagnostics_only": os.environ.get("EXT_EVAL_DIAGNOSTICS", "0") == "1",
        "environment": environment_record(),
        "output_json": str(work / "metrics.json"),
        "per_block_json": str(work / "per-block.json"),
        "manifest_sha256": info.get("sha256"),
        "manifest": manifest,
    }
    spec_path = work / "spec.json"
    write_json(spec_path, spec_payload)

    timeout = int(os.environ.get("EXT_EVAL_LAUNCH_TIMEOUT", "14400"))
    run_info = run_launcher(name, spec_path, work, timeout, arm=arm, micro_override=micro)
    summary["launcher"] = {key: run_info[key] for key in ("exit_code", "log", "seconds")}
    summary["launcher"]["nproc"] = int(os.environ.get("EXT_EVAL_NPROC", "1"))

    metrics_path = work / "metrics.json"
    if not metrics_path.is_file():
        tail = Path(run_info["log"]).read_text(errors="replace")[-6000:]
        summary["status"] = "failed: no metrics.json"
        summary["launcher_log_tail"] = tail
        write_json(out_root() / ("%s-summary.json" % name), summary)
        log("EXT_EVAL_FAILED no metrics.json; launcher tail follows")
        log(tail)
        return 1
    metrics = json.loads(metrics_path.read_text())
    summary["metrics"] = metrics
    summary["prefix_table"] = {key: value["loss"] for key, value in metrics["prefixes"].items()}
    reference = FULL_DEV_REFERENCE.get(tag)
    if reference and "1024" in summary["prefix_table"]:
        value = summary["prefix_table"]["1024"]
        summary["sanity"] = {
            "eval_full_dev_reference": reference,
            "prefix_1024": value,
            "relative_delta": (value - reference) / reference,
            "within_2_percent": abs(value - reference) / reference <= 0.02,
        }
    anchor = spec.get("val") if local else None
    if anchor and "1024" in summary["prefix_table"]:
        # The 1C arms are anchored to their own reported val: different sample, so a level shift
        # is expected; what matters is that it is the same shift for all six arms.
        value = summary["prefix_table"]["1024"]
        summary["anchor"] = {"reported_val_17242": anchor, "prefix_1024": value,
                             "relative_delta": (value - anchor) / anchor}
    summary["status"] = "ok"
    summary["elapsed_seconds"] = round(time.monotonic() - started, 1)
    try:
        root = out_root()
    except Exception as error:
        log("EXT_EVAL_OUT_ROOT_FAILED %s (falling back to the job tmp)" % error)
        root = work
    write_json(root / ("%s-metrics.json" % name), metrics)
    write_json(root / ("%s-summary.json" % name), summary)
    per_block = work / "per-block.json"
    if per_block.is_file():
        shutil.copyfile(per_block, root / ("%s-per-block.json" % name))
    shutil.copyfile(Path(run_info["log"]), root / ("%s-launcher-tail.log" % name))
    upload_diag("%s-metrics.json" % name, root / ("%s-metrics.json" % name))
    upload_diag("%s-summary.json" % name, root / ("%s-summary.json" % name))
    if per_block.is_file():
        upload_diag("%s-per-block.json" % name, root / ("%s-per-block.json" % name))
    log("EXT_EVAL_SUMMARY " + json.dumps(
        {"tag": name, "arm": arm, "prefix_table": summary["prefix_table"],
         "sanity": summary.get("sanity"), "anchor": summary.get("anchor"),
         "tokens_scored": metrics.get("tokens_scored"),
         "elapsed_seconds": summary["elapsed_seconds"],
         "data_sha256": metrics["data"]["file_sha256"],
         "weights_sha256": metrics["checkpoint"]["weights_sha256"],
         "out": str(root)}, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default=os.environ.get("EXT_EVAL_MODE", "probe"),
                        choices=["probe", "probe-local", "eval"])
    parser.add_argument("tag", nargs="?", default=os.environ.get("EXT_EVAL_TAG", ""))
    parser.add_argument("--repeat", action="store_true",
                        default=os.environ.get("EXT_EVAL_REPEAT", "0") == "1")
    args = parser.parse_args()
    if args.mode == "probe":
        probe()
        return 0
    if args.mode == "probe-local":
        probe_local()
        return 0
    if not args.tag:
        raise SystemExit("eval mode needs a checkpoint tag")
    return evaluate(args.tag, repeat=args.repeat)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("EXT_EVAL_CRASH", flush=True)
        raise SystemExit(1)
