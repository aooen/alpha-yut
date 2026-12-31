import os
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

if sys.platform == "darwin":
    os.environ.setdefault("CC", "/usr/bin/clang")
    os.environ.setdefault("CXX", "/usr/bin/clang++")
    os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", "11.0")

flags = ["/O2"] if sys.platform == "win32" else ["-O3"]
setup(
    ext_modules=[
        Pybind11Extension(
            "yut._core",
            ["native/module.cpp"],
            cxx_std=17,
            extra_compile_args=flags,
            depends=[
                "native/" + name + ".hpp"
                for name in ("rules", "network", "bots", "search", "simulation", "bindings")
            ],
        )
    ],
    cmdclass={"build_ext": build_ext},
)
