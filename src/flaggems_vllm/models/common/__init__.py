# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expose cross-model operators with overrides for the active vendor."""

from flaggems_vllm import runtime as _runtime
from flaggems_vllm.models.common import ops as _common_ops

_vendor = _runtime.device.vendor_name
if _vendor == "thead":
    from flaggems_vllm.models.common.thead import ops as _backend_ops
elif _vendor == "ascend":
    from flaggems_vllm.models.common.ascend import ops as _backend_ops
elif _vendor == "metax":
    from flaggems_vllm.models.common.metax import ops as _backend_ops
elif _vendor == "hygon":
    from flaggems_vllm.models.common.hygon import ops as _backend_ops
elif _vendor == "mthreads":
    from flaggems_vllm.models.common.mthreads import ops as _backend_ops
else:
    _backend_ops = None

# Vendor exports override matching defaults in this package only.
__all__ = []
for _ops in (_common_ops, _backend_ops):
    if _ops is None:
        continue
    for _name in _ops.__all__:
        globals()[_name] = getattr(_ops, _name)
        if _name not in __all__:
            __all__.append(_name)
