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

import os

from flaggems_vllm.runtime.backend.backend_utils import VendorDescriptor

ARCH_MAP = {"gfx938": "gfx938"}


def get_arch_key(torch_device_object, device=0):
    """Identify Hygon gfx938 (BW1101) without classifying gfx936 as gfx938."""
    arch = os.environ.get("ARCH", "").lower()
    if arch in {"gfx938", "bw1101"}:
        return "gfx938"
    try:
        if not torch_device_object.is_available():
            return None
        gcn_arch = str(
            getattr(
                torch_device_object.get_device_properties(device), "gcnArchName", ""
            )
        ).split(":", 1)[0]
    except Exception:
        return None
    return "gfx938" if gcn_arch == "gfx938" else None


vendor_info = VendorDescriptor(
    vendor_name="hygon",
    device_name="cuda",
    device_query_cmd="hy-smi",
    triton_extra_name="hip",
)

CUSTOMIZED_UNUSED_OPS = ()

__all__ = ["*"]
