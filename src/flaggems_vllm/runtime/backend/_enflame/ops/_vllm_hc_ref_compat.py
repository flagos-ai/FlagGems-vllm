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

"""vLLM qwen4_exp HC reference compatibility for the enflame GCU backend.

vLLM registers its ``qwen4_exp_hc_*`` custom ops on
``current_platform.dispatch_key``.  On a GCU host vLLM resolves
``UnspecifiedPlatform``, whose dispatch key is ``CPU``, while GCU tensors carry
``PrivateUse1``.  Calls to ``torch.ops.vllm.qwen4_exp_hc_*`` therefore land in
the CPU fallback and the Triton kernels receive host pointers, which the GCU
launcher rejects (``Pointer argument (at 0) cannot be accessed from Kurama``).
Without the reference runnable, ``tests/test_hc_gate_mix.py`` fails before the
FlagGems implementation is ever compared.

Re-register the module's own implementations for the ``PrivateUse1`` key so
the reference runs its unchanged Triton kernels on GCU.  On hosts where vLLM
resolves a GPU platform the shim never installs.
"""

import sys

_VLLM_HC_MODULE = "vllm.models.qwen4_exp.nvidia.ops.hc"

_HC_CUSTOM_OPS = {
    "qwen4_exp_grouped_gemma_rmsnorm": "_grouped_gemma_rmsnorm",
    "qwen4_exp_hc_silu": "_hc_silu",
    "qwen4_exp_hc_gate_mix": "_hc_gate_mix",
    "qwen4_exp_hc_combine": "_hc_combine",
    "qwen4_exp_hc_combine_norm": "_hc_combine_norm",
}

_lib_holder = None


def _patch_module(module):
    global _lib_holder
    if getattr(module, "_flaggems_gcu_hc_ref_compat", False):
        return
    torch_utils = sys.modules.get("vllm.utils.torch_utils")
    vllm_lib = getattr(torch_utils, "vllm_lib", None)
    if vllm_lib is None:
        raise RuntimeError("vllm.utils.torch_utils is not loaded")

    for op_name, func_name in _HC_CUSTOM_OPS.items():
        func = getattr(module, func_name, None)
        if func is None or not callable(func):
            continue
        vllm_lib.impl(op_name, func, dispatch_key="PrivateUse1")
    module._flaggems_gcu_hc_ref_compat = True
    _lib_holder = vllm_lib


class _PatchingLoader:
    def __init__(self, real_loader):
        self._real_loader = real_loader

    def create_module(self, spec):
        return self._real_loader.create_module(spec)

    def exec_module(self, module):
        self._real_loader.exec_module(module)
        try:
            _patch_module(module)
        except Exception:
            pass


class _VllmHcRefCompatFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _VLLM_HC_MODULE or fullname in sys.modules:
            return None
        try:
            start = sys.meta_path.index(self) + 1
        except ValueError:
            return None
        for finder in sys.meta_path[start:]:
            spec = finder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchingLoader(spec.loader)
                return spec
        return None


def install_vllm_hc_ref_compat():
    """Install the vLLM qwen4_exp HC GCU dispatch compat (idempotent)."""
    module = sys.modules.get(_VLLM_HC_MODULE)
    if module is not None:
        _patch_module(module)
    for finder in sys.meta_path:
        if isinstance(finder, _VllmHcRefCompatFinder):
            return
    sys.meta_path.insert(0, _VllmHcRefCompatFinder())
