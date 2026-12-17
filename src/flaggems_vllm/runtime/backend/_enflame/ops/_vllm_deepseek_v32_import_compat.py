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

"""Import compatibility for vLLM's DeepSeek V3.2 kernel module on GCU.

``tests/test_fused_norm_rope.py`` and ``benchmark/test_fused_norm_rope.py``
import ``vllm.models.deepseek_v32.common.kernels``. Importing that submodule
first executes ``vllm/models/deepseek_v32/__init__.py``, which selects the
model classes and transitively imports ``vllm.distributed`` / ``zmq``; the GCU
image ships no ``zmq``, so the package import fails with ``ModuleNotFoundError``
and the benchmark skips its vLLM baseline instead of timing it.

The kernel submodule itself only depends on ``vllm.platforms``,
``vllm.triton_utils`` and ``vllm.utils.torch_utils`` -- all importable here --
and runs correctly on GCU.  This finder wraps the ``deepseek_v32`` package
loader so that, when its ``__init__`` raises ``ImportError`` (a missing
dependency), the package namespace falls back to a path-only package, letting
``common.kernels`` load normally.  On hosts where the real package imports,
the loader executes the original ``__init__`` untouched and the shim is
transparent.

Remove this shim once the image ships vLLM's runtime dependencies (``zmq``).
"""

import sys

_VLLM_DEEPSEEK_V32_PKG = "vllm.models.deepseek_v32"


class _FallbackLoader:
    """Execute the real package ``__init__``; degrade to path-only on failure."""

    def __init__(self, real_loader):
        self._real_loader = real_loader

    def create_module(self, spec):
        return self._real_loader.create_module(spec)

    def exec_module(self, module):
        path = list(getattr(module, "__path__", []))
        keep = {
            name: module.__dict__.get(name)
            for name in ("__name__", "__loader__", "__package__", "__spec__")
        }
        try:
            self._real_loader.exec_module(module)
        except ImportError:
            module.__dict__.clear()
            module.__dict__.update(keep)
            module.__path__ = path


class _VllmDeepseekV32CompatFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _VLLM_DEEPSEEK_V32_PKG or fullname in sys.modules:
            return None
        try:
            start = sys.meta_path.index(self) + 1
        except ValueError:
            return None
        for finder in sys.meta_path[start:]:
            spec = finder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _FallbackLoader(spec.loader)
                return spec
        return None


def install_vllm_deepseek_v32_import_compat():
    """Install the vLLM deepseek_v32 import compatibility finder (idempotent)."""
    module = sys.modules.get(_VLLM_DEEPSEEK_V32_PKG)
    if module is not None:
        return
    for finder in sys.meta_path:
        if isinstance(finder, _VllmDeepseekV32CompatFinder):
            return
    sys.meta_path.insert(0, _VllmDeepseekV32CompatFinder())
