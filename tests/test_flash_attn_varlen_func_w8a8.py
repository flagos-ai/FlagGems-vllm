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

import inspect

import pytest

import flaggems_vllm
from flaggems_vllm import flash_attn_varlen_func_w8a8_fp8 as w8a8_varlen
from flaggems_vllm.ops.attention import flash_attn_varlen_func as fa2_varlen


# OPTest reads the timeout from test_<op>.py for the entire accuracy process,
# which collects both the FP8 and INT8 suites under this marker.
@pytest.mark.op_timeout(2400)
@pytest.mark.flash_attn_varlen_func_w8a8
def test_flash_attn_varlen_func_w8a8_fp8_signature():
    assert inspect.signature(w8a8_varlen) == inspect.signature(fa2_varlen)
    assert flaggems_vllm.flash_attn_varlen_func_w8a8_fp8 is w8a8_varlen
