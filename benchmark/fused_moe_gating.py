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

"""Per-platform precision coverage for ``fused_experts_impl`` tests."""

import torch

import flaggems_vllm


def _is_h800_class():
    """Return True on NVIDIA Hopper (H800/H20/H100) CUDA devices."""
    if flaggems_vllm.vendor_name != "nvidia":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception:
        return False
    return 90 <= major * 10 + minor < 100


# Coverage policy: NVIDIA Hopper (H800 class) and MThreads run plain, FP8,
# and block-wise FP8; every other platform runs plain and INT8 W8A8.
RUN_FP8_MODES = flaggems_vllm.vendor_name == "mthreads" or _is_h800_class()
RUN_INT8_MODES = not RUN_FP8_MODES
