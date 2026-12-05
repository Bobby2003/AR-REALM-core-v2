"""RT3D 扩展加载器：优先预编译 pyd（ext/，毫秒级 import），回退 JIT 编译。"""
from __future__ import annotations
import os, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_EXT_DIR = _ROOT / "ext"
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))


def load_rt3d_ext(name: str):
    """name: rt3d_tsdf | rt3d_mc | rt3d_pose2。优先导入预编译 pyd。"""
    import importlib
    try:
        mod = importlib.import_module(name)
        return mod
    except Exception:
        pass
    # 回退：JIT 编译
    from torch.utils.cpp_extension import load
    sources = {
        "rt3d_tsdf": str(_ROOT / "csrc" / "tsdf_kernels.cu"),
        "rt3d_mc": str(_ROOT / "csrc" / "mc_kernel.cu"),
        "rt3d_pose2": str(_ROOT / "csrc" / "pose_kernel_v2.cu"),
    }[name]
    return load(name=name, sources=[sources], extra_cuda_cflags=["-O3", "--use_fast_math"])
