import pytest
import torch

from stage3_moe.fp8_gemm import _dequantize_torch, dequantize
from stage3_moe.te_fp8_emulation import _Gemm, _Linear, _quantize_mx, _quantize_mx_torch, recipe_from_argv

mx = pytest.importorskip("stage3_moe.mxfp8_triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only Triton kernels")


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("shape", [(1, 32), (7, 96), (250, 64), (33, 130)])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_quantize_mx_bit_exact(dtype, shape, input_dtype):
    torch.manual_seed(110)
    x = torch.randn(shape, device="cuda", dtype=input_dtype)
    x = x * torch.logspace(-3, 3, shape[1], device="cuda", dtype=input_dtype)
    x[0, :] = 0
    if shape[1] >= 32:
        x[min(1, shape[0] - 1), :32] = torch.exp2(torch.arange(-16, 16, device="cuda", dtype=input_dtype))
    q0, s0 = _quantize_mx_torch(x, dtype, 1)
    q1, s1 = mx.quantize_mx(x, dtype)
    assert torch.equal(s0, s1)
    assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8))


def test_quantize_mx_strided_and_dispatch(monkeypatch):
    base = torch.randn(96, 37, device="cuda", dtype=torch.bfloat16)
    x = base.t()
    q0, s0 = _quantize_mx_torch(x, torch.float8_e4m3fn, 1)
    monkeypatch.setenv("STAGE3_MOE_MXFP8_TRITON", "1")
    q1, s1 = _quantize_mx(x, torch.float8_e4m3fn, 1)
    assert torch.equal(s0, s1)
    assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8))


def _powers(shape):
    return torch.exp2(torch.randint(-12, 12, shape, device="cuda", dtype=torch.float32))


@pytest.mark.parametrize("shape", [(7, 96), (250, 64), (33, 130)])
def test_dequantize_grid_bit_exact_and_dispatch(shape, monkeypatch):
    m, n = shape
    codes, row_scale = _quantize_mx_torch(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16), torch.float8_e5m2, 1
    )
    for x, scale in [
        (codes, row_scale),
        (codes.t(), row_scale.t()),
        (codes, _powers((m, n))),
        (codes, _powers(((m + 31) // 32, (n + 31) // 32))),
    ]:
        expected = _dequantize_torch(x, scale, 32)
        actual = mx.dequantize_grid(x, scale, 32)
        assert torch.equal(expected, actual)
        assert actual.stride() == expected.stride(), (expected.stride(), actual.stride())
        monkeypatch.setenv("STAGE3_MOE_MXFP8_TRITON", "1")
        assert torch.equal(expected, dequantize(x, scale, 32))
        monkeypatch.delenv("STAGE3_MOE_MXFP8_TRITON")


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_nonfinite_quantize_and_dequantize_match_reference(dtype):
    x = torch.zeros(4, 64, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = torch.nan
    x[1, 0] = torch.inf
    x[1, 1] = 1
    x[2, 0] = -torch.inf
    q0, s0 = _quantize_mx_torch(x, dtype, 1)
    q1, s1 = mx.quantize_mx(x, dtype)
    assert torch.equal(s0, s1)
    assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8))
    for codes, scale in [(q0, s0), (q0.t(), s0.t())]:
        expected = _dequantize_torch(codes, scale, 32)
        actual = mx.dequantize_grid(codes, scale, 32)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_grouped_linear_forward_backward_bit_exact(input_dtype, monkeypatch):
    def run(enabled):
        monkeypatch.setenv("STAGE3_MOE_MXFP8_TRITON", str(enabled))
        torch.manual_seed(300)
        _, recipe = recipe_from_argv(["--fp8-format", "hybrid", "--fp8-recipe", "mxfp8"])
        x = torch.randn(250, 64, device="cuda", dtype=input_dtype, requires_grad=True)
        weights = [torch.randn(16, 64, device="cuda", dtype=input_dtype, requires_grad=True) for _ in range(2)]
        grad = torch.randn(250, 16, device="cuda", dtype=torch.bfloat16)
        y = _Linear.apply(x, [70, 180], [_Gemm(recipe), _Gemm(recipe)], *weights)
        y.backward(grad)
        return y.detach(), x.grad, weights[0].grad, weights[1].grad

    expected = run(0)
    actual = run(1)
    for reference, optimized in zip(expected, actual):
        assert reference.stride() == optimized.stride()
        assert torch.equal(reference, optimized)
