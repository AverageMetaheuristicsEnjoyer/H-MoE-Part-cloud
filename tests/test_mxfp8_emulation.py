"""MXFP8 emulation: 32-block E8M0 scales, hybrid E4M3/E5M2, correct axes incl. non-divisible dims."""
import math

import pytest
import torch

from stage3_moe.fp8_gemm import dequantize, fp8_gemm
from stage3_moe.te_fp8_emulation import (BLOCK, MXBLOCK, _Gemm, _Linear, _quantize_blocks,
                                       _quantize_mx, recipe_from_argv)


def _mx_recipe():
    _, r = recipe_from_argv(["--fp8-format", "hybrid", "--fp8-recipe", "mxfp8"])
    return r


def _bw_recipe():
    _, r = recipe_from_argv(["--fp8-format", "e4m3", "--fp8-recipe", "blockwise"])
    return r


def test_scale_exact_e8M0_and_no_max_saturation():
    torch.manual_seed(0)
    x = torch.randn(64, 128) * torch.logspace(-3, 3, 128)
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        codes, scale = _quantize_mx(x, dtype, 1)
        assert scale.shape == (64, 128 // 32)
        logs = torch.log2(scale)
        assert torch.allclose(logs, logs.round(), atol=1e-6)
        blocks = x.float().view(64, 4, 32)
        amax = blocks.abs().amax(dim=-1)
        emax = math.floor(math.log2(torch.finfo(dtype).max))
        expect = torch.pow(2.0, torch.ceil(torch.log2(amax.clamp_min(1e-30))) - emax)
        assert torch.allclose(scale, expect, rtol=1e-6)
        # round-up keeps the block max inside the format range: codes max <= 2^emax < format max
        assert codes.float().abs().max() <= 2.0 ** emax


def test_dequantize_remainder_uses_explicit_block():
    # grid has ceil(dim/block) entries; row 127 of a 250-row weight must still use block 0 (128-block)
    codes = torch.ones(250, 64, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[1.0], [2.0]])
    rec = dequantize(codes, scale, BLOCK)
    assert rec.shape == (250, 64)
    assert rec[127, 0] == 1.0 and rec[128, 0] == 2.0 and rec[249, 0] == 2.0
    # MXFP8 32-block along columns with a remainder (64 -> 2 blocks, 96 -> 3)
    c2 = torch.ones(8, 96, dtype=torch.float8_e4m3fn)
    s2 = torch.arange(1, 4, dtype=torch.float32).repeat(8, 1)
    r2 = dequantize(c2, s2, MXBLOCK)
    assert r2[0, 31] == 1.0 and r2[0, 32] == 2.0 and r2[0, 95] == 3.0


def test_w_quantized_along_contracted_axis_for_dx():
    torch.manual_seed(2)
    w = torch.randn(48, 64)  # N=48, K=64
    gemm = _Gemm(_mx_recipe())
    fwd, bwd = gemm.quantize("w", w, torch.float8_e4m3fn)
    assert fwd[1].shape == (48, 64 // 32)          # 1x32 along K for Y
    assert bwd[1].shape == ((48 + 31) // 32, 64)   # 1x32 along N for dX (ceil grid)
    # dX operand dequantized with block=32 must reproduce a along-N quantization of w
    ref_codes, ref_scale = _quantize_mx(w.t(), torch.float8_e4m3fn, 1)
    assert torch.equal(bwd[0], ref_codes.t())
    assert torch.equal(bwd[1], ref_scale.t())


def _recorded_backward(recipe, m, k, n, monkeypatch):
    """Exact plumbing guard: record the operands backward actually feeds fp8_gemm, then check
    w.grad/x.grad equal mm of those SAME operands (no re-quantization), and that the operand
    axes are the contracted ones (dW: (N,M)x(M,K); dX: (M,N)x(N,K))."""
    import stage3_moe.te_fp8_emulation as te
    calls = []
    real = te.fp8_gemm

    def rec(a, sa, b, sb, dt, out=None, block=128):
        calls.append((a, sa, b, sb, dt, block))
        return real(a, sa, b, sb, dt, out, block)

    monkeypatch.setattr(te, "fp8_gemm", rec)
    torch.manual_seed(3)
    x = torch.randn(m, k, requires_grad=True)
    w = torch.randn(n, k, requires_grad=True)
    y = _Linear.apply(x, [m], [_Gemm(recipe)], w)
    g = torch.randn(m, n)
    y.backward(g)
    dw = [c for c in calls if c[0].shape == (n, m) and c[2].shape == (m, k)]
    dx = [c for c in calls if c[0].shape == (m, n) and c[2].shape == (n, k)]
    assert len(dw) == 1 and len(dx) == 1, "backward must issue one dW and one dX GEMM with contracted axes"
    assert torch.equal(w.grad, real(*dw[0][:4], dw[0][4], None, dw[0][5]))
    assert torch.equal(x.grad, real(*dx[0][:4], dx[0][4], None, dx[0][5]))
    return dw[0], dx[0]


def test_mxfp8_backward_nondivisible_tokens(monkeypatch):
    dw, dx = _recorded_backward(_mx_recipe(), 250, 64, 16, monkeypatch)  # M=250 not divisible by 32
    assert dw[5] == MXBLOCK and dx[5] == MXBLOCK


def test_blockwise_backward_nondivisible_regression(monkeypatch):
    dw, dx = _recorded_backward(_bw_recipe(), 250, 64, 16, monkeypatch)  # M=250 not divisible by 128
    assert dw[5] == BLOCK and dx[5] == BLOCK


def _per_tensor_backward(recipe_name, fmt, monkeypatch):
    _, recipe = recipe_from_argv(["--fp8-format", fmt, "--fp8-recipe", recipe_name])
    _recorded_backward(recipe, 250, 64, 16, monkeypatch)


def test_delayed_backward_nondivisible_cpu(monkeypatch):
    _per_tensor_backward("delayed", "hybrid", monkeypatch)


def test_tensorwise_backward_nondivisible_cpu(monkeypatch):
    _per_tensor_backward("tensorwise", "e4m3", monkeypatch)


def test_empty_segment_skipped():
    recipe = _mx_recipe()
    gemm = _Gemm(recipe)
    w = torch.randn(16, 64)
    x = torch.randn(0, 64)
    y = _Linear.apply(x, [0], [gemm], w)
    assert y.shape == (0, 16)


def test_recipe_hybrid_and_native_guard(monkeypatch):
    rest, recipe = recipe_from_argv(["--fp8-format", "hybrid", "--fp8-recipe", "mxfp8", "--lr", "1e-3"])
    assert rest == ["--lr", "1e-3"]
    assert recipe["dtype_fwd"] == torch.float8_e4m3fn
    assert recipe["dtype_bwd"] == torch.float8_e5m2
    with pytest.raises(ValueError):
        recipe_from_argv(["--fp8-format", "e4m3", "--fp8-recipe", "mxfp8"])
    import stage3_moe.fp8_gemm as fg
    import stage3_moe.pretrain_gpt as pg
    monkeypatch.setattr(fg, "emulated", lambda: False)
    with pytest.raises(ValueError):
        pg.validate_axis("adamw_fp8gemm_state_fp32", "fp32",
                         ["--fp8-format", "hybrid", "--fp8-recipe", "mxfp8"], 20, 100)
