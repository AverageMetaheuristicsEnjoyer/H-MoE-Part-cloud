"""Extended-validation block evaluation of a weights-only MCore checkpoint (2026-12-03).

Protocol (colleague's file, 2026-11-25):
  * the block file is GPT-2 uint16: 32,768 blocks x 1,025 tokens = 33,587,200 tokens
    = 67,174,400 bytes; blocks are independent -- no context is carried across them;
  * block k is scored through the model's own language-model loss path: input is tokens
    0..1,023, targets are tokens 1..1,024, i.e. exactly 1,024 next-token predictions;
  * a prefix N in {1024, 2048, 4096, 8192, 16384, 32768} is the mean loss over the first N
    blocks in file order, so the prefixes are cumulative and one pass produces all of them.

Why this module and not MCore's evaluator: the stock evaluate() consumes the indexed
development split at --seq-length (2,048-token sequences with MCore's own window and
loss-mask rules). This protocol fixes a different unit -- a 1,025-token block with 1,024
predictions and no cross-block context -- so the loop is explicit here while everything
that decides *what the model is* still comes from MCore: the checkpoint is loaded by
megatron.training.training.setup_model_and_optimizer (the same seam that
stage3_moe/lm_eval_mcore.py and stage3_moe/full_dev_capture.py use), and the loss is
GPTModel.compute_language_model_loss -- the very function loss_func calls in
pretrain_gpt.forward_step. No math, dtype, or model change is made here.

Installed only when STAGE3_MOE_EXT_BLOCK_EVAL names a spec JSON (launcher mode
eval-ext-blocks). After writing its own metrics JSON the process exits: the point of the
run is the block loop, not a following MCore validation pass.
"""
import json
import os
import sys
import time
from pathlib import Path

SPEC_VERSION = 1


def _rank():
    """Global rank, so only rank 0 writes files or speaks for the run."""
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _core(module):
    """The bare GPTModel under MCore's wrappers (Float16Module -> DDP -> GPTModel).

    The wrappers hide the model's own methods, and the number of layers of wrapping is a
    configuration detail (a single rank still gets Float16Module and DDP), so unwrap until
    there is nothing left to unwrap.
    """
    seen = 0
    while hasattr(module, "module") and seen < 8:
        module = module.module
        seen += 1
    return module


def _sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _blocks(path, block_len, n_blocks):
    """Memory-map the uint16 block file after checking its exact size."""
    import numpy as np

    expected = block_len * n_blocks * 2
    size = os.path.getsize(path)
    if size != expected:
        raise RuntimeError(
            "block file %s is %d bytes, expected %d (%d blocks x %d tokens x 2 bytes, uint16)"
            % (path, size, expected, n_blocks, block_len)
        )
    return np.memmap(path, dtype=np.uint16, mode="r", shape=(n_blocks, block_len))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def run_blocks(model, spec):
    """Score blocks in file order and return the prefix table plus the per-block sums."""
    import numpy as np
    import torch

    from megatron.training import get_args

    args = get_args()
    block_len = int(spec["block_len"])
    n_blocks = int(spec["n_blocks"])
    predictions = block_len - 1
    prefixes = {int(value) for value in spec["prefixes"]}
    if max(prefixes) > n_blocks:
        raise RuntimeError("prefix %d exceeds %d blocks" % (max(prefixes), n_blocks))
    if args.iteration != int(spec["iteration"]):
        raise RuntimeError(
            "loaded checkpoint is at iteration %s, spec expects %s"
            % (args.iteration, spec["iteration"])
        )
    if not args.no_load_optim or not args.no_load_rng:
        raise RuntimeError("block eval requires --no-load-optim --no-load-rng (weights-only load)")

    module = model[0]
    module.eval()
    # No dropout in this config; eval() also pins the router/MoE code paths to inference.
    for parameter in module.parameters():
        parameter.requires_grad_(False)

    blocks = _blocks(spec["blocks_path"], block_len, n_blocks)
    position_ids = torch.arange(predictions, dtype=torch.long, device="cuda").unsqueeze(0)
    results = {}
    per_block = []
    loss_sum = 0.0
    tokens = 0
    started = time.monotonic()
    progress_every = max(256, int(spec.get("progress_every", 1024)))
    rank = _rank()
    if rank == 0:
        print(
            "EXT_BLOCK_EVAL_START blocks=%d block_len=%d predictions_per_block=%d prefixes=%s "
            "cuda=%s iteration=%s world=%d"
            % (n_blocks, block_len, predictions, sorted(prefixes),
               torch.cuda.get_device_name(0), args.iteration,
               torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1),
            flush=True,
        )
    with torch.no_grad():
        for index in range(n_blocks):
            row = torch.from_numpy(np.array(blocks[index], dtype="int64")).cuda()
            inputs = row[:-1].unsqueeze(0)  # [b=1, s=1024]
            labels = row[1:].unsqueeze(0)  # [b=1, s=1024]
            # MCore's own loss path: GPTModel computes vocab_parallel_cross_entropy on fp32
            # logits and returns the per-token NLL as [s, b] in fp32.
            losses = module(inputs, position_ids, None, labels=labels)
            block_sum = float(losses.double().sum().item())
            if block_sum != block_sum or block_sum in (float("inf"), float("-inf")):
                raise RuntimeError("non-finite loss at block %d: %r" % (index, block_sum))
            per_block.append(block_sum)
            loss_sum += block_sum
            tokens += predictions
            done = index + 1
            if done in prefixes:
                results[str(done)] = {
                    "blocks": done,
                    "tokens": tokens,
                    "loss_sum": loss_sum,
                    "loss": loss_sum / tokens,
                }
            if rank == 0 and (done % progress_every == 0 or done == n_blocks):
                elapsed = time.monotonic() - started
                rate = tokens / elapsed if elapsed else 0.0
                print(
                    "EXT_BLOCK_EVAL_PROGRESS blocks=%d/%d tokens=%d loss=%.6f "
                    "tokens_per_s=%.1f elapsed_s=%.1f"
                    % (done, n_blocks, tokens, loss_sum / tokens, rate, elapsed),
                    flush=True,
                )
    elapsed = time.monotonic() - started
    if tokens != n_blocks * predictions:
        raise RuntimeError(
            "token accounting mismatch: %d != %d" % (tokens, n_blocks * predictions)
        )
    return results, per_block, tokens, elapsed


def independent_check(module, spec, blocks, position_ids):
    """Re-derive a few block losses by hand and compare with the MCore loss path.

    The main loop trusts GPTModel.compute_language_model_loss. Here the same blocks are
    scored twice on the same weights: once through that function and once through a plain
    forward + torch.nn.functional.cross_entropy in float32. The two must agree to 1e-4
    relative; an agreement isolates "different protocol" from "bug in this loop" when a
    number looks surprising.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    count = int(spec.get("independent_check_blocks", 8))
    rows = []
    for index in range(min(count, len(blocks))):
        row = torch.from_numpy(np.array(blocks[index], dtype="int64")).cuda()
        inputs = row[:-1].unsqueeze(0)
        labels = row[1:].unsqueeze(0)
        with torch.no_grad():
            logits_a = module(inputs, position_ids, None)  # [b, s, vocab] bf16
            logits_b = module(inputs, position_ids, None)
            forward_repeatable = bool(torch.equal(logits_a, logits_b))
            forward_max_abs_diff = (
                0.0 if forward_repeatable else float((logits_a - logits_b).abs().max().item())
            )
            # Same logits, two loss implementations: isolates the loss math itself.
            manual_sum = float(
                F.cross_entropy(logits_a[0].float(), labels[0], reduction="sum").double().item()
            )
            method_sum = float(
                _core(module).compute_language_model_loss(
                    labels, logits_a.transpose(0, 1).contiguous()
                ).double().sum().item()
            )
            # The production path (model.forward with labels) versus the hand calculation.
            forward_sum = float(module(inputs, position_ids, None, labels=labels).double().sum().item())
        same_logits_diff = abs(manual_sum - method_sum)
        rows.append({
            "block": index,
            "manual_loss_sum": manual_sum,
            "method_loss_sum": method_sum,
            "forward_loss_sum": forward_sum,
            "same_logits_rel_diff": same_logits_diff / abs(method_sum) if method_sum else None,
            "forward_vs_manual_rel_diff": (
                abs(forward_sum - manual_sum) / abs(manual_sum) if manual_sum else None
            ),
            "forward_repeatable": forward_repeatable,
            "forward_repeat_max_abs_diff": forward_max_abs_diff,
        })
        del logits_a, logits_b
    worst = max(row["same_logits_rel_diff"] or 0.0 for row in rows) if rows else None
    worst_forward = max(row["forward_vs_manual_rel_diff"] or 0.0 for row in rows) if rows else None
    repeatable = all(row["forward_repeatable"] for row in rows) if rows else None
    tolerance = float(spec.get("independent_check_tolerance", 1e-4))
    passed = bool(worst is not None and worst <= tolerance)
    if _rank() == 0:
        print(
            "EXT_BLOCK_EVAL_INDEPENDENT_CHECK blocks=%d same_logits_max_rel=%.3e tolerance=%.1e "
            "passed=%s forward_repeatable=%s forward_vs_manual_max_rel=%.3e"
            % (len(rows), worst if worst is not None else float("nan"), tolerance, passed,
               repeatable, worst_forward if worst_forward is not None else float("nan")),
            flush=True,
        )
    return {"blocks_checked": len(rows), "tolerance": tolerance,
            "same_logits_max_rel_diff": worst, "passed": passed,
            "forward_repeatable": repeatable,
            "forward_vs_manual_max_rel_diff": worst_forward, "rows": rows}


def run(model, spec):
    import torch

    blocks_path = Path(spec["blocks_path"])
    payload = {
        "spec_version": SPEC_VERSION,
        "tag": spec["tag"],
        "label": spec.get("label"),
        "checkpoint": {
            "hf_repo": spec.get("hf_repo"),
            "hf_prefix": spec.get("hf_prefix"),
            "iteration": spec.get("iteration"),
            "staged_dir": spec.get("staged_dir"),
            "weights_sha256": spec.get("weights_sha256"),
            "weights_bytes": spec.get("weights_bytes"),
        },
        "data": {
            "blocks_path": str(blocks_path),
            "file_bytes": blocks_path.stat().st_size,
            "file_sha256": _sha256(blocks_path),
            "block_len": int(spec["block_len"]),
            "n_blocks": int(spec["n_blocks"]),
            "predictions_per_block": int(spec["block_len"]) - 1,
            "manifest_sha256": spec.get("manifest_sha256"),
            "manifest": spec.get("manifest"),
        },
        "protocol": {
            "unit": "1,025-token block, 1,024 next-token predictions, no cross-block context",
            "prefix_definition": "mean loss over the first N blocks in file order",
            "loss": "GPTModel.compute_language_model_loss (vocab_parallel_cross_entropy, fp32) "
                    "summed per block and divided by the token count",
            "batch_size": 1,
            "eval_micro_batch": 1,
            "blocks_per_forward": 1,
            "dtype": "bf16 model weights/compute, fp32 loss (MCore eval path)",
        },
        "runtime": {
            "cuda": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "environment": spec.get("environment"),
            "argv": list(sys.argv),
        },
    }
    blocks = _blocks(spec["blocks_path"], int(spec["block_len"]), int(spec["n_blocks"]))
    position_ids = torch.arange(int(spec["block_len"]) - 1, dtype=torch.long, device="cuda").unsqueeze(0)
    payload["independent_check"] = independent_check(model[0], spec, blocks, position_ids)
    if spec.get("diagnostics_only"):
        # Cheap mode for settling a numerical question without spending the full block pass.
        if _rank() == 0:
            payload["prefixes"] = {}
            payload["tokens_scored"] = 0
            payload["elapsed_seconds"] = 0.0
            _write_json(spec["output_json"], payload)
            print("EXT_BLOCK_EVAL_DIAGNOSTICS_DONE", flush=True)
        return
    results, per_block, tokens, elapsed = run_blocks(model, spec)
    payload["prefixes"] = results
    payload["tokens_scored"] = tokens
    payload["elapsed_seconds"] = round(elapsed, 3)
    payload["tokens_per_second"] = round(tokens / elapsed, 1) if elapsed else None
    if _rank() != 0:
        # Every rank runs the loop (identical inputs, no cross-rank collective in this path);
        # only rank 0 owns the artifacts and the summary line.
        return
    _write_json(spec["output_json"], payload)
    if spec.get("per_block_json"):
        _write_json(
            spec["per_block_json"],
            {
                "tag": spec["tag"],
                "block_len": int(spec["block_len"]),
                "predictions_per_block": int(spec["block_len"]) - 1,
                "prefixes": sorted(int(value) for value in spec["prefixes"]),
                "loss_sums": [round(value, 6) for value in per_block],
            },
        )
    for key in sorted(results, key=int):
        print(
            "EXT_BLOCK_EVAL_PREFIX blocks=%s loss=%.6f tokens=%d"
            % (key, results[key]["loss"], results[key]["tokens"]),
            flush=True,
        )
    print(
        "EXT_BLOCK_EVAL_RESULT "
        + json.dumps(
            {
                "tag": spec["tag"],
                "prefixes": {key: results[key]["loss"] for key in results},
                "tokens_scored": tokens,
                "elapsed_seconds": payload["elapsed_seconds"],
                "output_json": str(spec["output_json"]),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def install(spec_path):
    import megatron.training.training as training

    spec = json.loads(Path(spec_path).read_text())
    if spec.get("spec_version") != SPEC_VERSION:
        raise RuntimeError("unsupported block-eval spec version %r" % (spec.get("spec_version"),))
    print("EXT_BLOCK_EVAL installed spec=%s tag=%s" % (spec_path, spec["tag"]), flush=True)
    previous = training.setup_model_and_optimizer

    def setup_and_evaluate(*args, **kwargs):
        models, optimizer, scheduler = previous(*args, **kwargs)
        try:
            run(models, spec)
        except Exception as error:  # report and fail loudly, never silently
            import traceback

            traceback.print_exc()
            print("EXT_BLOCK_EVAL_ERROR %s: %s" % (type(error).__name__, error), flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        if _rank() == 0:
            print("EXT_BLOCK_EVAL_DONE exiting before any training/validation step", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    training.setup_model_and_optimizer = setup_and_evaluate
    return spec
