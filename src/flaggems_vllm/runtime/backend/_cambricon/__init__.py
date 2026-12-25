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

from flaggems_vllm.runtime.backend.backend_utils import VendorDescriptor

vendor_info = VendorDescriptor(
    vendor_name="cambricon",
    device_name="mlu",
    device_query_cmd="cnmon",
    dispatch_key="PrivateUse1",
    fp64_enabled=False,
)

CUSTOMIZED_UNUSED_OPS = ()

__all__ = ["*"]


def __getattr__(name):
    # Vendor discovery imports every descriptor, including on non-MLU hosts.
    if name == "TOTAL_CORE_NUM":
        from flag_gems.runtime.backend._cambricon.utils import TOTAL_CORE_NUM

        return TOTAL_CORE_NUM
    raise AttributeError(name)
