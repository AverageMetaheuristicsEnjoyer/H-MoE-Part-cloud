"""Transformer Engine FP8 recipes of the FP8-GEMM arms, emulated (STAGE3_MOE_FP8_BACKEND=emulated).

MCore then builds the model without TE FP8 (pretrain_gpt.py removes the --fp8-* flags), and the linear
layers of every transformer layer -- fused QKV with its input RMSNorm, attention output, dense MLP, shared
expert and the grouped routed experts -- quantize their GEMM operands here, as TE would for the recipe, and
multiply them with stage3_moe.fp8_gemm.fp8_gemm (BF16 dequantization + ordinary GEMM). Everything else,
including the router, core attention and the output layer, stays BF16 as under TE FP8.

Per recipe, for Y = X W^T, dX = G W and dW = G^T X:
  delayed     one scale per tensor from the amax history (--fp8-amax-history-len, --fp8-amax-compute-algo,
              --fp8-margin), kept per GEMM for X, W and G; HYBRID = E4M3 forward, E5M2 gradients
  tensorwise  one scale per tensor from the tensor's own amax
  blockwise   E4M3; X and G in 1x128 blocks along the contracted dimension (rows for Y and dX, tokens for
              dW), W in 128x128 blocks; FP32 scales (NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1)
Values beyond the FP8 range saturate. Differences from TE: the amax is not reduced across data-parallel
ranks, the delayed history starts from the first tensor it sees (TE starts from scale 1 or from the history
in a checkpoint), and the RMSNorm before a fused linear runs in FP32 autograd.
"""
import math
import os

import torch

from stage3_moe.fp8_gemm import fp8_gemm

BLOCK = 128
MXBLOCK = 32
FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def _saturate(x, dtype):
    limit = torch.finfo(dtype).max
    return x.clamp(-limit, limit).to(dtype)


def _quantize_blocks(x, dtype, rows):
    """x (M, K) in blocks of rows x 128; returns the codes and the inverse scales, (M or M/128, K/128)."""
    m, k = x.shape
    pad_m, pad_k = (-m) % rows, (-k) % BLOCK
    padded = torch.nn.functional.pad(x.float(), (0, pad_k, 0, pad_m))
    blocks = padded.view((m + pad_m) // rows, rows, (k + pad_k) // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=(1, 3))
    scale = torch.where(amax > 0, torch.finfo(dtype).max / amax, torch.ones_like(amax))
    codes = _saturate(blocks * scale[:, None, :, None], dtype).view(m + pad_m, k + pad_k)[:m, :k]
    return codes, scale.reciprocal()


def _quantize_mx_torch(x, dtype, rows):
    """MXFP8: blocks of rows x 32 along the contracted dim, one shared E8M0 (power-of-two) scale per block.

    scale = 2^(ceil(log2(amax)) - emax_elem) so amax/scale <= 2^emax_elem <= the format max (round-up
    variant, no saturation); codes are the saturated E4M3/E5M2 values of x/scale. Returns (codes, dequant_scale).
    """
    m, k = x.shape
    pad_m, pad_k = (-m) % rows, (-k) % MXBLOCK
    padded = torch.nn.functional.pad(x.float(), (0, pad_k, 0, pad_m))
    blocks = padded.view((m + pad_m) // rows, rows, (k + pad_k) // MXBLOCK, MXBLOCK)
    amax = blocks.abs().amax(dim=(1, 3))
    emax = math.floor(math.log2(torch.finfo(dtype).max))
    exp = torch.where(amax > 0, torch.ceil(torch.log2(amax.clamp_min(1e-30))), torch.zeros_like(amax))
    dequant_scale = torch.pow(2.0, exp - emax)
    codes = _saturate(blocks / dequant_scale[:, None, :, None], dtype).view(m + pad_m, k + pad_k)[:m, :k]
    return codes, dequant_scale


def _quantize_mx(x, dtype, rows):
    if rows == 1 and x.is_cuda and x.numel() and os.environ.get("STAGE3_MOE_MXFP8_TRITON") == "1":
        from stage3_moe.mxfp8_triton import quantize_mx

        return quantize_mx(x, dtype)
    return _quantize_mx_torch(x, dtype, rows)


class _TensorScale:
    """Per-tensor scale of one operand of one GEMM: delayed (amax history) or current (tensorwise)."""

    def __init__(self, recipe):
        self.recipe = recipe
        self.history = None
        self.scale = None

    def quantize(self, x, dtype):
        limit = torch.finfo(dtype).max
        margin = 2 ** self.recipe["margin"]
        amax = x.detach().abs().amax().float().reshape(1)
        current = torch.where(amax > 0, limit / amax, torch.ones_like(amax))
        if self.recipe["recipe"] == "tensorwise":
            scale = current
        else:
            if self.history is None:
                self.history, self.scale = amax.repeat(self.recipe["history"]), current / margin
            scale = self.scale
            # TE records this amax and computes the scale of the next use from the updated history.
            self.history = torch.cat([amax, self.history[:-1]])
            reference = self.history.max().reshape(1) if self.recipe["algo"] == "max" else amax
            self.scale = torch.where(reference > 0, limit / reference / margin, self.scale)
        return _saturate(x.float() * scale, dtype), scale.reciprocal()


def _t(scale):
    return scale if scale.numel() == 1 else scale.t()


class _Gemm:
    """Quantization state of one GEMM (one linear layer, or one expert of a grouped linear)."""

    def __init__(self, recipe):
        self.recipe = recipe
        self.scales = {role: _TensorScale(recipe) for role in ("x", "w", "g")}

    def quantize(self, role, x, dtype):
        """Codes and scales of x (M, K) for a GEMM that contracts K, and of x^T (K, M) contracting M."""
        if self.recipe["recipe"] == "blockwise":
            if role == "w":
                codes, scale = _quantize_blocks(x, dtype, BLOCK)
                return (codes, scale), (codes, scale)  # 128x128 square blocks: same grid for Y and dX
            return _quantize_blocks(x, dtype, 1), _quantize_blocks(x.t(), dtype, 1)
        if self.recipe["recipe"] == "mxfp8":
            if role == "w":
                fwd = _quantize_mx(x, dtype, 1)                      # 1x32 along K for Y = X W^T
                bc, bs = _quantize_mx(x.t(), dtype, 1)               # 1x32 along N for dX = G W
                return fwd, (bc.t(), bs.t())
            return _quantize_mx(x, dtype, 1), _quantize_mx(x.t(), dtype, 1)
        codes, scale = self.scales[role].quantize(x, dtype)
        # Second return = the orientation the backward consumer of this role needs:
        # w feeds dX = G W as (N, K); x/g feed dW = G^T X transposed ((K, M) / (N, M)).
        if role == "w":
            return (codes, scale), (codes, scale)
        return (codes, scale), (codes.t(), scale)


class _Linear(torch.autograd.Function):
    """y = x W_e^T on consecutive row segments of x, one segment per GEMM (a single one for a plain linear)."""

    @staticmethod
    def forward(ctx, x, splits, gemms, *weights):
        recipe = gemms[0].recipe
        fwd, bwd = recipe["dtype_fwd"], recipe["dtype_bwd"]
        blk = MXBLOCK if recipe["recipe"] == "mxfp8" else BLOCK
        x2d = x.reshape(-1, x.shape[-1])
        outputs, saved = [], []
        for gemm, weight, part in zip(gemms, weights, torch.split(x2d, splits)):
            if part.shape[0] == 0:
                outputs.append(part.new_empty(0, weight.shape[0], dtype=torch.bfloat16))
                saved.append(None)
                continue
            (x_q, x_s), x_col = gemm.quantize("x", part, fwd)
            w_fwd, w_bwd = gemm.quantize("w", weight.detach(), fwd)
            outputs.append(fp8_gemm(x_q, x_s, w_fwd[0].t(), _t(w_fwd[1]), torch.bfloat16, block=blk))
            saved.append((x_col, w_bwd[0], w_bwd[1]))
        ctx.splits, ctx.gemms, ctx.saved, ctx.shape, ctx.dtype, ctx.bwd = splits, gemms, saved, x.shape, x.dtype, bwd
        ctx.weight_meta = [(w.shape, w.dtype) for w in weights]
        y = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        g2d = grad.reshape(-1, grad.shape[-1])
        blk = MXBLOCK if ctx.gemms[0].recipe["recipe"] == "mxfp8" else BLOCK
        dx, dw = [], []
        for gemm, saved, (shape, dtype), part in zip(ctx.gemms, ctx.saved, ctx.weight_meta, torch.split(g2d, ctx.splits)):
            if saved is None:
                dx.append(part.new_zeros(0, ctx.shape[-1], dtype=ctx.dtype))
                dw.append(torch.zeros(shape, dtype=dtype, device=grad.device))
                continue
            (x_t, x_ts), w_q, w_s = saved
            (g_q, g_s), (g_t, g_ts) = gemm.quantize("g", part, ctx.bwd)
            dx.append(fp8_gemm(g_q, g_s, w_q, w_s, ctx.dtype, block=blk))
            dw.append(fp8_gemm(g_t, g_ts, x_t.t(), _t(x_ts), dtype, block=blk))
        ctx.saved = None
        return (torch.cat(dx).view(ctx.shape) if len(dx) > 1 else dx[0].view(ctx.shape)), None, None, *dw


def _rmsnorm(x, weight, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight.float()


def recipe_from_argv(argv):
    """The TE recipe the --fp8-* flags describe, with MCore's defaults; returns (argv without them, recipe)."""
    values = {"--fp8-format": None, "--fp8-recipe": None, "--fp8-amax-history-len": "1",
              "--fp8-amax-compute-algo": "most_recent", "--fp8-margin": "0"}
    rest, i = [], 0
    while i < len(argv):
        if argv[i] in values:
            values[argv[i]] = argv[i + 1]
            i += 2
            continue
        rest.append(argv[i])
        i += 1
    fp8_format, recipe = values["--fp8-format"], values["--fp8-recipe"]
    if recipe not in ("delayed", "tensorwise", "blockwise", "mxfp8") or fp8_format not in ("hybrid", "e4m3"):
        raise ValueError(f"no emulation for --fp8-format {fp8_format} --fp8-recipe {recipe}")
    if recipe == "blockwise" and fp8_format != "e4m3":
        raise ValueError("the blockwise recipe is E4M3 only")
    if recipe == "mxfp8" and fp8_format != "hybrid":
        raise ValueError("the mxfp8 recipe is HYBRID (E4M3 forward, E5M2 gradients)")
    return rest, {
        "recipe": recipe,
        "dtype_fwd": FP8["e4m3"],
        "dtype_bwd": FP8["e5m2"] if fp8_format == "hybrid" else FP8["e4m3"],
        "history": int(values["--fp8-amax-history-len"]),
        "algo": values["--fp8-amax-compute-algo"],
        "margin": int(values["--fp8-margin"]),
    }


def _patch(module, recipe, eps):
    import transformer_engine.pytorch as te

    if isinstance(module, te.GroupedLinear):
        gemms = [_Gemm(recipe) for _ in range(module.num_gemms)]
        weights = [getattr(module, f"weight{i}") for i in range(module.num_gemms)]

        def forward(x, m_splits, *args, **kwargs):
            return _Linear.apply(x, list(m_splits), gemms, *weights), None
    else:
        gemms = [_Gemm(recipe)]
        norm = isinstance(module, te.LayerNormLinear)

        def forward(x, *args, **kwargs):
            inp = _rmsnorm(x, module.layer_norm_weight, eps) if norm else x
            return _Linear.apply(inp, [x[..., 0].numel()], gemms, module.weight).to(x.dtype), None
    module.forward = forward


def install(models, recipe):
    """Route every TE linear of every transformer layer through the emulated recipe."""
    import transformer_engine.pytorch as te
    from megatron.core.transformer.transformer_layer import TransformerLayer

    count = 0
    for model in models:
        for layer in model.modules():
            if not isinstance(layer, TransformerLayer):
                continue
            config = layer.config
            if config.normalization != "RMSNorm" or config.layernorm_zero_centered_gamma or config.add_bias_linear:
                raise RuntimeError("TE FP8 emulation: expected RMSNorm without zero-centred gamma and bias-free linears")
            for module in layer.modules():
                if isinstance(module, (te.Linear, te.LayerNormLinear, te.GroupedLinear)):
                    _patch(module, recipe, config.layernorm_epsilon)
                    count += 1
    print(f"TE_FP8_EMULATION_INSTALLED linears={count} recipe={recipe['recipe']} history={recipe['history']} "
          f"algo={recipe['algo']} fwd={recipe['dtype_fwd']} bwd={recipe['dtype_bwd']} "
          f"triton={os.environ.get('STAGE3_MOE_MXFP8_TRITON') == '1'}", flush=True)
    return count
