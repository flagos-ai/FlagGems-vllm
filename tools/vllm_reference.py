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

"""Optional native references for tests and benchmarks, never production."""

import importlib
import subprocess
import sys
from functools import lru_cache


@lru_cache(None)
def load_vllm_custom_op(name):
    """Probe native initialization outside pytest before loading a reference.

    Some vendor images contain a vLLM extension that aborts during import.
    Python exception handling cannot protect the collecting pytest process
    from SIGABRT. Only optional native comparisons use this probe; accuracy
    tests keep their independent reference regardless of its result.
    """
    probe = """
import sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except ImportError:
    pass
import torch
import flaggems_vllm
import vllm._custom_ops
assert hasattr(torch.ops._C, sys.argv[1])
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe, name],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, "optional vLLM native reference initialization timed out"
    if result.returncode:
        return None, (
            "optional vLLM native reference unavailable "
            f"(isolated probe exited {result.returncode})"
        )
    try:
        importlib.import_module("vllm._custom_ops")
        torch = importlib.import_module("torch")
        return getattr(torch.ops._C, name), ""
    except (ImportError, AttributeError, RuntimeError) as error:
        return None, f"optional vLLM native reference unavailable: {error}"
