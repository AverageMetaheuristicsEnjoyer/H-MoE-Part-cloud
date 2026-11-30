"""FP8 GEMM backend: native FP8 kernels or software emulation.

STAGE3_MOE_FP8_BACKEND selects it:
  auto      (default) native on compute capability >= 9.0, emulated on older devices (e.g. A100)
  native    COAT Triton/cuBLASLt FP8 kernels and Transformer Engine FP8; fails on an unsupported device
  emulated  the same FP8 operands -- E4M3/E5M2 codes and the scales of the native recipe -- but every
            FP8 GEMM goes through `fp8_gemm` below, which dequantizes both operands to BF16 and calls an
            ordinary BF16 GEMM. Quantization, saved FP8 activations and the rest of the flow are unchanged.

`fp8_gemm` is the only place where an emulated FP8 GEMM is executed. To run on another device with
native FP8 GEMMs (e.g. Ascend through torch_npu), replace its body with that device's scaled FP8 matmul.
"""
import functools
import os

import torch


@functools.lru_cache(maxsize=None)
def emulated() -> bool:
    mode = os.environ.get("STAGE3_MOE_FP8_BACKEND", "auto")
    if mode not in {"auto", "native", "emulated"}:
        raise ValueError("STAGE3_MOE_FP8_BACKEND must be auto, native or emulated")
    if mode == "emulated":
        return True
    # LOCAL_RANK: called before torch.distributed sets the device, so do not touch device 0 from every rank.
    device = int(os.environ.get("LOCAL_RANK", "0"))
    supported = torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 9
    if mode == "native" and not supported:
        raise RuntimeError("native FP8 GEMMs need compute capability >= 9.0; use STAGE3_MOE_FP8_BACKEND=emulated")
    return not supported


def backend() -> str:
    return "emulated" if emulated() else "native"


def _dequantize_torch(x, scale, block=128):
    """BF16 values of an FP8 matrix. `scale` is one value for the whole tensor or a grid with one value per
    block; a grid dimension equal to the matrix dimension has blocks of 1 along it, otherwise of `block`."""
    if scale.numel() == 1:
        return (x.float() * scale.float().reshape(())).to(torch.bfloat16)
    rows, cols = x.shape
    scale = scale.float()
    # The scale grid has ceil(dim/block) entries; repeat by the explicit block and trim the remainder
    # (integer division of dim by grid size would under-state the block when dim % block != 0).
    if scale.shape[0] != rows:
        scale = scale.repeat_interleave(block, dim=0)[:rows]
    if scale.shape[1] != cols:
        scale = scale.repeat_interleave(block, dim=1)[:, :cols]
    return (x.float() * scale).to(torch.bfloat16)


def dequantize(x, scale, block=128):
    if block == 32 and scale.numel() > 1 and x.is_cuda and os.environ.get("STAGE3_MOE_MXFP8_TRITON") == "1":
        from stage3_moe.mxfp8_triton import dequantize_grid

        return dequantize_grid(x, scale, block)
    return _dequantize_torch(x, scale, block)


def fp8_gemm(a, scale_a, b, scale_b, out_dtype, out=None, block=128):
    """(a * scale_a) @ (b * scale_b) for FP8 a (M, K) and b (K, N); scales as in dequantize.
    block is the scale-grid block (128 TE blockwise, 32 MXFP8); per-tensor scales ignore it."""
    y = torch.mm(dequantize(a, scale_a, block), dequantize(b, scale_b, block))
    if out is None:
        return y.to(out_dtype)
    return out.copy_(y)
