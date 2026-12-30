# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension

# PEP 517 frontends need not put the source directory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_cpp import (  # noqa: E402
    WRAPPER_ABI,
    build_extension,
    native_package,
    selected_backend,
    wrapper_packages,
)

backend = selected_backend()
root, native_requirement = native_package(backend)
python_version = version("flaggems-vllm")


class NativeBuild(BuildExtension):
    def run(self):
        super().run()
        # Readable before dlopen, even if the installed Torch ABI has changed.
        info = {
            "backend": backend,
            "wrapper_abi": WRAPPER_ABI,
            "torch": version("torch"),
            "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
            "native": native_requirement,
            "flaggems_vllm": python_version,
        }
        binary = Path(self.get_ext_fullpath("flaggems_vllm._cpp_ops"))
        binary.with_name("_cpp_build.json").write_text(
            json.dumps(info, sort_keys=True) + "\n", encoding="utf-8"
        )


setup(
    name=f"flaggems-vllm-cpp-{backend.lower()}",
    version=python_version,
    packages=wrapper_packages(backend),
    include_package_data=False,
    package_dir={"flaggems_vllm_cpp": "python/flaggems_vllm_cpp"},
    # Never reuse a previous backend's staged Python modules or object files.
    options={"build": {"build_base": f"build/{backend.lower()}"}},
    install_requires=[f"flaggems-vllm=={python_version}", native_requirement],
    ext_modules=[build_extension(backend, root)],
    cmdclass={"build_ext": NativeBuild},
)
