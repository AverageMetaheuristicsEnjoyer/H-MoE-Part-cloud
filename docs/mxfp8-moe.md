# MXFP8 W8A8G8 for Stage III MoE

## Recipe and relation to the dense implementation

The MoE path emulates **1x32 blocks with an E8M0 power-of-two scale rounded up**:
E4M3 for forward operands and E5M2 for gradients (HYBRID). It covers the
transformer `Linear`, `LayerNormLinear`, and grouped expert `GroupedLinear`
modules. The router, core attention, embedding, and output layer remain BF16.

The colleague's dense branch `modernTalker/Efficient-Training@mxfp8-muon`
uses `microxcaling` with E4M3 for W/A/G and a different model/schedule.
That recipe is not silently substituted here: MoE keeps the HYBRID recipe of
its experiment, and grouped experts use the MoE-specific wrapper in
`stage3_moe/te_fp8_emulation.py`. No `microxcaling` installation is needed.

Native TE MXFP8 requires sm100. On H100 use `STAGE3_MOE_FP8_BACKEND=emulated`
(as below); this remains emulation, not native MXFP8 acceleration.

## Cloud.ru smoke: focused tests + two real training steps

Submit this repository's branch with `scripts/cloud_mxfp8_smoke.sh` as entry,
`--image torch28`, and one or four GPUs. The script checks the focused tests,
then runs `mxfp8-smoke`: two real steps, no checkpoints and no final
validation/test. Expected evidence is `TE_FP8_EMULATION_INSTALLED`,
iteration 2/2, `TRAIN_EXIT=0`, and `MXFP8_SMOKE_EXIT=0`.

The equivalent local-to-cloud command is:

```bash
export STAGE3_MOE_FP8_COMPUTE_ARGS="--fp8-format hybrid --fp8-recipe mxfp8"
export STAGE3_MOE_FP8_BACKEND=emulated
export STAGE3_MOE_MXFP8_TRITON=1
export STAGE3_MOE_MICRO_BATCH=13
export STAGE3_MOE_LOG_ROOT=/workspace-SR006.nfs3/hmoe-cloud/pretrain
export STAGE3_MOE_DATA_CACHE_PATH=/tmp/stage3-mxfp8-smoke-cache
export STAGE3_MOE_PROPAGATE_EXIT=1
bash scripts/run_stage3_moe_pretrain.sh adamw_fp8gemm_state_fp32 mxfp8-smoke
```

For Muon, use `muon_fp8gemm_state_fp32` as the first argument.

## Full training

The data prefixes default to `/home/jovyan/data/fineweb-edu-gpt2-megatron/data`.
Set `STAGE3_MOE_DATA_ROOT` and a durable `STAGE3_MOE_CKPT_ROOT` as needed.
The original `full` launcher is unchanged: it starts from scratch when its
checkpoint directory is empty and resumes from its latest checkpoint otherwise.

```bash
export STAGE3_MOE_FP8_COMPUTE_ARGS="--fp8-format hybrid --fp8-recipe mxfp8"
export STAGE3_MOE_FP8_BACKEND=emulated
export STAGE3_MOE_MXFP8_TRITON=1
export STAGE3_MOE_MICRO_BATCH=13
export STAGE3_MOE_CKPT_ROOT=/workspace-SR006.nfs3/hmoe-checkpoints/stage3
export STAGE3_MOE_LOG_ROOT=/workspace-SR006.nfs3/hmoe-cloud/pretrain
export STAGE3_MOE_DATA_CACHE_PATH=/tmp/stage3-mxfp8-cache
export STAGE3_MOE_PROPAGATE_EXIT=1

bash scripts/run_stage3_moe_pretrain.sh adamw_fp8gemm_state_fp32 full
bash scripts/run_stage3_moe_pretrain.sh muon_fp8gemm_state_fp32 full
```

Use different checkpoint roots or `STAGE3_MOE_RUN_SUFFIX` values for
independent replicates. To run the original slower PyTorch reference instead
of the optimized Triton path, set `STAGE3_MOE_MXFP8_TRITON=0` (or unset it).

Each run writes `results.jsonl` with the requested recipe, FP8 backend, and
`environment.mxfp8_triton`. The optimized path keeps FP32 dequantization
scales, NaN/Inf propagation, and transposed operand layouts. Focused tests are
in `tests/test_mxfp8_emulation.py` and `tests/test_mxfp8_triton.py`.
