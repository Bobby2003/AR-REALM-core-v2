"""Locate / build the RT3D CUDA kernels (tree/RealTime3D/csrc) for this torch/CUDA.

The copies under tree/RealTime3D/ext/*.pyd fail to import here ("DLL missing"), but the
torch_extensions cache built earlier with the same torch 2.6+cu124 loads fine:
    %LOCALAPPDATA%/torch_extensions/torch_extensions/Cache/py310_cu124/rt3d_*/rt3d_*.pyd
`load_rt3d()` is what live_scan.py uses.

If the cache is missing this script falls back to JIT (needs MSVC cl.exe on PATH, i.e. run
from a "x64 Native Tools" prompt / vcvars64.bat) - the build can take minutes.

    python build_rt3d.py
"""
from __future__ import annotations
import importlib.util
import os
import sys


def cache_dir():
    return os.path.join(os.environ.get('LOCALAPPDATA', ''), 'torch_extensions', 'torch_extensions',
                        'Cache', 'py310_cu124')


def load_rt3d(names=('rt3d_tsdf', 'rt3d_mc', 'rt3d_pose2')):
    """Load the RT3D CUDA extensions (from the torch_extensions cache); returns dict or None."""
    import torch  # noqa: F401  (must be imported before loading the extensions)
    mods = {}
    for n in names:
        p = os.path.join(cache_dir(), n, n + '.pyd')
        if not os.path.isfile(p):
            return None
        spec = importlib.util.spec_from_file_location(n, p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods[n] = m
    return mods


if __name__ == '__main__':
    mods = load_rt3d(('rt3d_tsdf', 'rt3d_mc'))
    if mods is not None:
        print('rt3d extensions loaded from torch_extensions cache:', sorted(mods))
        sys.exit(0)
    print('cache missing -> JIT build (needs vcvars64 / cl.exe on PATH)')
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.9')
    from torch.utils.cpp_extension import load
    here = os.path.dirname(os.path.abspath(__file__))
    csrc = os.path.join(os.path.dirname(here), 'tree', 'RealTime3D', 'csrc')
    src = {'rt3d_tsdf': 'tsdf_kernels.cu', 'rt3d_mc': 'mc_kernel.cu', 'rt3d_pose2': 'pose_kernel_v2.cu'}
    for n, f in src.items():
        load(name=n, sources=[os.path.join(csrc, f)], extra_cuda_cflags=['-O3', '--use_fast_math'])
        print('built', n)
