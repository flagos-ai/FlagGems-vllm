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

import sys

import torch_lpu  # noqa: F401

from flaggems_vllm.runtime.backend.backend_utils import VendorDescriptor

vendor_info = VendorDescriptor(
    vendor_name="evas",
    device_name="lpu",
    device_query_cmd="ev-smi",
    dispatch_key="PrivateUse1",
    triton_extra_name="evas",
    fp64_enabled=False,
    int64_enabled=False,
)

CUSTOMIZED_UNUSED_OPS = ()


def _install_evas_pointwise_compat():
    import importlib

    try:
        from flag_gems.runtime.backend._evas.utils.pointwise_dynamic import (
            _coalesce,
            _evas_num_programs,
            _evas_program_id,
        )
        from flag_gems.utils.tensor_wrapper import StridedBuffer as _FGStridedBuffer
    except ImportError:
        return

    tw = importlib.import_module("flaggems_vllm.utils.tensor_wrapper")
    pd = importlib.import_module("flaggems_vllm.utils.pointwise_dynamic")
    ext = importlib.import_module("flaggems_vllm.utils.triton_lang_extension")

    # Align StridedBuffer identity with FlagGems so FlagTree EVAS buffer_bridge
    # recognizes wrappers produced by flaggems_vllm.utils.pointwise_dynamic.
    tw.StridedBuffer = _FGStridedBuffer
    pd.StridedBuffer = _FGStridedBuffer
    ext.program_id = _evas_program_id
    ext.num_programs = _evas_num_programs

    if getattr(pd.PointwiseDynamicFunction, "_evas_patched", False):
        return

    orig_prepare = pd.PointwiseDynamicFunction.prepare_args

    def _evas_prepare_args(self, *args, _skip_tensor_check=False, **kwargs):
        ndim, args, kwargs = orig_prepare(
            self, *args, _skip_tensor_check=_skip_tensor_check, **kwargs
        )
        bufs = [x for x in (*args, *kwargs.values()) if isinstance(x, _FGStridedBuffer)]
        if len(bufs) < 1 or len(bufs[0].shape) < 2:
            return ndim, args, kwargs
        shape, strides = _coalesce(bufs[0].shape, [b.stride() for b in bufs])
        for b, st in zip(bufs, strides):
            b.shape, b._strides, b.ndim = shape, st, len(shape)
        return len(shape), args, kwargs

    pd.PointwiseDynamicFunction.prepare_args = _evas_prepare_args
    pd.PointwiseDynamicFunction._evas_patched = True

    if hasattr(pd.KernelGenerator, "gen_signature_1d_tile"):
        orig_gen_1d = pd.KernelGenerator.gen_signature_1d_tile

        # Keep tiles_per_cta dynamic while specializing strides to tl.constexpr.
        def _evas_gen_signature_1d_tile(self, code):
            buf = pd.IndentedBuffer()
            orig_gen_1d(self, buf)
            for line in buf.getvalue().splitlines():
                if "_stride" in line:
                    line = line.replace(": int", ": tl.constexpr")
                code.writeline(line)

        pd.KernelGenerator.gen_signature_1d_tile = _evas_gen_signature_1d_tile


def _install_ops_overrides(exports: dict[str, object]) -> None:
    """Sync EVAS operator functions onto ``flaggems_vllm.ops`` and canonical submodules.

    ``SpecOpRegistrar`` only rewrites top-level ``flaggems_vllm.<op>`` bindings.
    Callers and official tests that import ``from flaggems_vllm.ops import <op>``
    or ``from flaggems_vllm.ops.<mod> import <op>`` would otherwise keep hitting
    the generic CUDA implementation.  Only untouched generic functions (whose
    ``__module__`` starts with ``"flaggems_vllm.ops"``) are replaced, so explicit
    user or test monkeypatches always win.
    """
    import inspect

    ops_pkg = sys.modules.get("flaggems_vllm.ops")
    if ops_pkg is None:
        return
    for name, evas_fn in exports.items():
        if not inspect.isfunction(evas_fn):
            continue
        generic_fn = getattr(ops_pkg, name, None)
        if (
            generic_fn is None
            or generic_fn is evas_fn
            or not inspect.isfunction(generic_fn)
        ):
            continue
        generic_mod_name = getattr(generic_fn, "__module__", "")
        if not generic_mod_name.startswith("flaggems_vllm.ops"):
            continue
        setattr(ops_pkg, name, evas_fn)
        canon_mod = sys.modules.get(generic_mod_name)
        if canon_mod is not None and getattr(canon_mod, name, None) is generic_fn:
            setattr(canon_mod, name, evas_fn)
        if generic_mod_name.startswith("flaggems_vllm.ops.FLA."):
            fla_pkg = sys.modules.get("flaggems_vllm.ops.FLA")
            if fla_pkg is not None and getattr(fla_pkg, name, None) is generic_fn:
                setattr(fla_pkg, name, evas_fn)


__all__ = ["vendor_info", "CUSTOMIZED_UNUSED_OPS"]
