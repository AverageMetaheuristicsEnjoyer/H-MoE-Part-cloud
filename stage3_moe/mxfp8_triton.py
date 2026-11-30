"""Opt-in Triton implementation of the MXFP8 1x32 codec and grid dequantization.

The PyTorch implementation remains the numerical reference and the default. These
kernels remove intermediate FP32 scale grids and dozens of small CUDA launches per
GEMM without changing the emulation to native MXFP8 (which H100 does not provide).
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _quantize_mx_kernel(
    x_ptr, q_ptr, scale_ptr, m, k, scale_k,
    x_stride_m, x_stride_k, q_stride_m, q_stride_k, scale_stride_m, scale_stride_k,
    emax: tl.constexpr, fp8_max: tl.constexpr,
):
    blocks_k = tl.cdiv(k, 32)
    pid = tl.program_id(0)
    row = pid // blocks_k
    block = pid % blocks_k
    offsets = block * 32 + tl.arange(0, 32)
    mask = offsets < k
    x = tl.load(x_ptr + row * x_stride_m + offsets * x_stride_k, mask=mask, other=0.0).to(tl.float32)
    abs_x = tl.abs(x)
    nan_count = tl.sum((abs_x != abs_x).to(tl.int32), axis=0)
    amax = tl.where(nan_count > 0, float("nan"), tl.max(abs_x, axis=0))
    exponent = tl.ceil(libdevice.log2(tl.maximum(amax, 1e-30)))
    exponent = tl.where(amax > 0, exponent, 0.0)
    scale = tl.exp2(exponent - emax)
    q = x / scale
    clamped = tl.minimum(tl.maximum(q, -fp8_max), fp8_max)
    q = tl.where(q != q, q, clamped)
    tl.store(q_ptr + row * q_stride_m + offsets * q_stride_k, q, mask=mask)
    tl.store(scale_ptr + row * scale_stride_m + block * scale_stride_k, scale)


def quantize_mx(x, dtype):
    """One kernel per 1x32-block MXFP8 quantization of a strided 2-D CUDA tensor."""
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("Triton MXFP8 quantization expects a non-empty 2-D tensor")
    if dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError("MXFP8 expects E4M3 or E5M2")
    m, k = x.shape
    scale_k = triton.cdiv(k, 32)
    q = torch.empty(x.shape, dtype=dtype, device=x.device)
    scale = torch.empty((m, scale_k), dtype=torch.float32, device=x.device)
    emax = math.floor(math.log2(torch.finfo(dtype).max))
    _quantize_mx_kernel[(m * scale_k,)](
        x, q, scale, m, k, scale_k,
        x.stride(0), x.stride(1), q.stride(0), q.stride(1), scale.stride(0), scale.stride(1),
        emax=emax, fp8_max=float(torch.finfo(dtype).max), num_warps=1,
    )
    return q, scale


@triton.jit
def _dequantize_grid_kernel(
    x_ptr, scale_ptr, out_ptr, m, n, scale_m, scale_n,
    x_stride_m, x_stride_n, scale_stride_m, scale_stride_n, out_stride_m, out_stride_n,
    block: tl.constexpr, row_identity: tl.constexpr, col_identity: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    x = tl.load(
        x_ptr + rows[:, None] * x_stride_m + cols[None, :] * x_stride_n,
        mask=mask, other=0.0,
    ).to(tl.float32)
    if row_identity:
        scale_rows = rows
    else:
        scale_rows = tl.minimum(rows // block, scale_m - 1)
    if col_identity:
        scale_cols = cols
    else:
        scale_cols = tl.minimum(cols // block, scale_n - 1)
    scale = tl.load(
        scale_ptr + scale_rows[:, None] * scale_stride_m + scale_cols[None, :] * scale_stride_n,
        mask=mask, other=0.0,
    ).to(tl.float32)
    out = (x * scale).to(tl.bfloat16)
    tl.store(
        out_ptr + rows[:, None] * out_stride_m + cols[None, :] * out_stride_n,
        out, mask=mask,
    )


def dequantize_grid(x, scale, block=32):
    """One-kernel equivalent of repeat_interleave(block) + FP32 multiply + BF16 cast."""
    if x.ndim != 2 or scale.ndim != 2:
        raise ValueError("grid dequantization expects 2-D codes and scales")
    m, n = x.shape
    scale_m, scale_n = scale.shape
    # The reference preserves a transposed operand as dense column-major BF16.
    # Keeping that layout is required for the same torch.mm kernel/reduction order.
    if x.stride(0) == 1 and x.stride(1) != 1:
        out = torch.empty_strided(x.shape, (1, x.shape[0]), dtype=torch.bfloat16, device=x.device)
    else:
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    if out.numel() == 0:
        return out
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    _dequantize_grid_kernel[grid](
        x, scale, out, m, n, scale_m, scale_n,
        x.stride(0), x.stride(1), scale.stride(0), scale.stride(1), out.stride(0), out.stride(1),
        block=block, row_identity=scale_m == m, col_identity=scale_n == n,
        BLOCK_M=64, BLOCK_N=64, num_warps=4,
    )
    return out
