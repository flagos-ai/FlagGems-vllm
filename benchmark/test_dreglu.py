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

import pytest
import torch

import flaggems_vllm

from . import base, consts

# Note: Importing transformer_engine (especially in some versions like py 3.10) may automatically
# configure the Root Logger (adding handlers). This may cause subsequent `logging.basicConfig`
# calls (used by FlagGems benchmark) to be ignored/no-op, leading to missing result log files.
# See: https://github.com/NVIDIA/TransformerEngine/issues/1065
try:
    from transformer_engine.pytorch import cpp_extensions as tex

    TE_OP = getattr(tex, "dreglu")
    TE_AVAILABLE = True
    GEMS_OP = getattr(flaggems_vllm, "dreglu")
except ImportError:
    TE_AVAILABLE = False
    TE_OP = None
    GEMS_OP = None


def _torch_dreglu_backward(grad_output, input_tensor, quantizer=None):
    x1, x2 = input_tensor.chunk(2, dim=-1)
    grad_x1 = grad_output * (x1 > 0).to(x1.dtype) * x2
    grad_x2 = grad_output * torch.relu(x1)
    return torch.cat((grad_x1, grad_x2), dim=-1)


if flaggems_vllm.vendor_name == "enflame" and not TE_AVAILABLE:
    # TransformerEngine is absent on GCU; fall back to the eager torch reference.
    TE_OP = _torch_dreglu_backward
    TE_AVAILABLE = True
    GEMS_OP = getattr(flaggems_vllm, "dreglu", None)


@pytest.mark.dreglu
@pytest.mark.skipif(not TE_AVAILABLE, reason="TransformerEngine not installed")
@pytest.mark.skipif(TE_OP is None, reason="'dreglu' not found in TransformerEngine")
@pytest.mark.skipif(GEMS_OP is None, reason="'dreglu' not found in FlagGems")
def test_dreglu():
    bench = base.TexGluBackwardBenchmark(
        op_name="dreglu",
        torch_op=TE_OP,
        gems_op=GEMS_OP,
        dtypes=consts.FLOAT_DTYPES,
        # TODO(Qiming): Is this flag correct?
        is_backward=False,
    )
    bench.run()
