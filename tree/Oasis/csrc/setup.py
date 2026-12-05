"""Oasis C++ 加速扩展构建（pybind11）。

编译（需要 VS 的 cl.exe 在 PATH）：
    call "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"
    python setup.py build_ext --inplace
"""
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "oasis_fast",
        ["oasis_fast.cpp"],
        cxx_std=17,
        extra_compile_args=["/O2", "/openmp"] if False else ["/O2"],
    ),
]

setup(
    name="oasis_fast",
    version="0.1.0",
    description="Oasis C++ acceleration",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
