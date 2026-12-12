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

"""Bind one process to an exclusive Ascend NPU on shared hosts.

The 910B boxes are shared: multiple containers run on the same box, and two
processes on one NPU poison each other's device context -- the later one dies
with ``AICore watchdog (507014)`` inside kernels that are perfectly healthy.
CANN latches ``ASCEND_RT_VISIBLE_DEVICES`` at the first device initialisation,
which happens while ``flaggems_vllm`` is imported (importing ``torch`` or
``torch_npu`` alone does not), so this module must be imported before the rest
of ``flaggems_vllm`` and it sets the variable while the package is loading.

A pipeline that already isolates the job with ``ASCEND_RT_VISIBLE_DEVICES`` is
left alone; ``FG_KDA_ASCEND_SHARED_DEVICE=1`` opts out; non-Ascend hosts and
single-NPU hosts are no-ops.  ``FG_KDA_ASCEND_DEVICE_BOUND=1`` records that
this process owns an exclusive card (the KDA tests read it to decide whether
the longest fused-gate rows can run).
"""

import os
import re
import subprocess


def _bind_exclusive_ascend_device():
    """Pick a driver-idle Ascend NPU and export ASCEND_RT_VISIBLE_DEVICES."""
    try:
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip():
            os.environ["FG_KDA_ASCEND_DEVICE_BOUND"] = "1"
            return
        if os.environ.get("FG_KDA_ASCEND_SHARED_DEVICE", "").strip() == "1":
            return
        if not os.path.exists("/dev/davinci0"):
            return
        devs = sorted(
            int(name[len("davinci") :])
            for name in os.listdir("/dev")
            if name.startswith("davinci") and name[len("davinci") :].isdigit()
        )
        if len(devs) <= 1:
            os.environ["FG_KDA_ASCEND_DEVICE_BOUND"] = "1"
            return

        try:
            out = subprocess.run(
                ["npu-smi", "info"], capture_output=True, text=True, timeout=15
            ).stdout
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            print("[ascend] npu-smi unavailable; device exclusivity not verified")
            return
        idle = sorted(
            int(m.group(1))
            for m in re.finditer(r"No running processes found in NPU (\d+)", out)
        )
        if not idle:
            print(
                "[ascend] every NPU reports a running process; "
                "running on a shared device"
            )
            return
        chosen = idle[0]
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(chosen)
        os.environ["FG_KDA_ASCEND_DEVICE_BOUND"] = "1"
        print(f"[ascend] process bound to exclusive NPU {chosen} (of {len(devs)})")
    except Exception as exc:  # noqa: BLE001 - never break the package import
        print(f"[ascend] exclusive device binding skipped: {exc!r}")


_bind_exclusive_ascend_device()
