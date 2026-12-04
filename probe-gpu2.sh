#!/bin/bash
echo "RANK=${OMPI_COMM_WORLD_RANK:-na} SIZE=${OMPI_COMM_WORLD_SIZE:-na} LOCAL=${OMPI_COMM_WORLD_LOCAL_RANK:-na}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L 2>&1 | head -4
python3 - <<'PY'
import torch
import triton
print('torch_devcount', torch.cuda.device_count())
print('torch_version', torch.__version__)
print('triton_version', triton.__version__)
import ctypes
import glob
import importlib.metadata
import os
import site
print('transformer_engine_dist', importlib.metadata.version('transformer-engine'))
roots = site.getsitepackages()
patterns = ['/usr/local/cuda*/lib*/libcudart.so*']
patterns += [root + '/nvidia/cuda_runtime/lib/libcudart.so*' for root in roots]
patterns += [root + '/torch/lib/libcudart.so*' for root in roots]
candidates = [path for pattern in patterns for path in glob.glob(pattern)]
print('cudart_candidates', candidates)
for path in candidates:
    try:
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        print('cudart_preloaded', path)
        break
    except OSError as exc:
        print('cudart_load_error', path, repr(exc))
try:
    import transformer_engine
    print('transformer_engine_version', transformer_engine.__version__)
except Exception as exc:
    print('transformer_engine_import_error', repr(exc))
PY
echo rankdone
