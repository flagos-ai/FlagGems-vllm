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
import subprocess
import sys
import textwrap

import pytest

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "mthreads",
    reason="MUSA torchada dispatch-key compatibility",
)


def test_kda_dispatch_registration_with_torchada_library_alias():
    """CUDA-to-PrivateUse1 aliasing must not duplicate KDA registrations.

    torchada rewrites ``Library.impl(..., "CUDA")`` to ``"PrivateUse1"`` on
    MUSA. The KDA projection and amp-copy operators previously registered
    both keys unconditionally, so importing FlagGems-vllm after torchada
    raised a duplicate-registration RuntimeError and left the whole backend
    unavailable. Import in a clean subprocess because operator registration
    is process-global.
    """
    code = textwrap.dedent(
        """
        import torch

        original_impl = torch.library.Library.impl

        def impl(self, op_name, fn, dispatch_key="", *, with_keyset=False, allow_override=False):
            if dispatch_key == "CUDA":
                dispatch_key = "PrivateUse1"
            return original_impl(
                self,
                op_name,
                fn,
                dispatch_key,
                with_keyset=with_keyset,
                allow_override=allow_override,
            )

        torch.library.Library.impl = impl
        import flaggems_vllm  # noqa: F401
        from flaggems_vllm.ops import run_kda_projection_overlap  # noqa: F401
        """
    )
    env = os.environ.copy()
    env["GEMS_VENDOR"] = "mthreads"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
