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

"""Expose shared DeepSeek-V4 operators with overrides for the active vendor."""

from flaggems_vllm import runtime as _runtime
from flaggems_vllm.models.deepseek_v4.common import ops as _common_ops

_vendor = _runtime.device.vendor_name
if _vendor == "thead":
    from flaggems_vllm.models.deepseek_v4.thead import ops as _backend_ops
elif _vendor == "ascend":
    from flaggems_vllm.models.deepseek_v4.ascend import ops as _backend_ops
elif _vendor == "metax":
    from flaggems_vllm.models.deepseek_v4.metax import ops as _backend_ops
elif _vendor == "hygon":
    from flaggems_vllm.models.deepseek_v4.hygon import ops as _backend_ops
elif _vendor == "mthreads":
    from flaggems_vllm.models.deepseek_v4.mthreads import ops as _backend_ops
else:
    _backend_ops = None

# Bind functions once in this model's namespace. Vendor exports take precedence.
__all__ = []
for _ops in (_common_ops, _backend_ops):
    if _ops is None:
        continue
    for _name in _ops.__all__:
        globals()[_name] = getattr(_ops, _name)
        if _name not in __all__:
            __all__.append(_name)
