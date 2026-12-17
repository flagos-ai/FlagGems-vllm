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

"""Import compatibility for vLLM's Kimi K3 RecoverSSM kernel on GCU.

The GCU image ships no ``pydantic`` / ``zmq``, so importing
``vllm.models.kimi_k3.nvidia.ops.recoverssm`` fails in the parent package
``__init__`` modules (``kimi_k3`` pulls the model config and its ``pydantic``
dependency; ``vllm.model_executor`` pulls distributed and its ``zmq``
dependency) and in its two helper imports (``mamba_utils`` and
``v1.attention.backends.utils`` both reach ``vllm.config``, which needs
``pydantic``).  The kernel module itself only needs ``vllm.triton_utils``
(importable here), the constant ``NULL_BLOCK_ID`` and the helper
``is_conv_state_dim_first``.

For exactly those module names, this finder executes the real loader first and
degrades only on ``ImportError``: packages become path-only, and the two helper
modules expose only the symbols the RecoverSSM module binds.  On hosts where
the real modules import (CUDA), the finder is a transparent passthrough.

Remove this shim once the image ships vLLM's runtime dependencies
(``pydantic`` / ``zmq``).
"""

import os
import sys

_VLLM_KDA_PACKAGES = (
    "vllm.models.kimi_k3",
    "vllm.models.kimi_k3.nvidia.ops",
    "vllm.model_executor",
)
_VLLM_KDA_MODULES = (
    "vllm.model_executor.layers.mamba.mamba_utils",
    "vllm.v1.attention.backends.utils",
)
_VLLM_KDA_TARGETS = _VLLM_KDA_PACKAGES + _VLLM_KDA_MODULES


def _mamba_conv_state_dim_first():
    return os.environ.get("VLLM_SSM_CONV_STATE_LAYOUT", "SD").upper() == "DS"


class _ImportCompatLoader:
    """Execute the real module; degrade only when it raises ImportError."""

    def __init__(self, real_loader, fullname):
        self._real_loader = real_loader
        self._fullname = fullname

    def create_module(self, spec):
        return self._real_loader.create_module(spec)

    def exec_module(self, module):
        keep = {
            name: module.__dict__.get(name)
            for name in ("__name__", "__loader__", "__package__", "__spec__")
        }
        path = list(getattr(module, "__path__", []))
        try:
            self._real_loader.exec_module(module)
        except ImportError:
            module.__dict__.clear()
            module.__dict__.update(keep)
            if path:
                module.__path__ = path
            elif self._fullname.endswith("mamba_utils"):
                module.is_conv_state_dim_first = _mamba_conv_state_dim_first
            else:
                module.NULL_BLOCK_ID = 0


class _VllmKdaImportCompatFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _VLLM_KDA_TARGETS or fullname in sys.modules:
            return None
        try:
            start = sys.meta_path.index(self) + 1
        except ValueError:
            return None
        for finder in sys.meta_path[start:]:
            spec = finder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _ImportCompatLoader(spec.loader, fullname)
                return spec
        return None


def install_vllm_kda_recoverssm_import_compat():
    """Install the vLLM RecoverSSM import compatibility finder (idempotent)."""
    for finder in sys.meta_path:
        if isinstance(finder, _VllmKdaImportCompatFinder):
            return
    sys.meta_path.insert(0, _VllmKdaImportCompatFinder())
