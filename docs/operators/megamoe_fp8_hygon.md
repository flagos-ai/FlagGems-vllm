# BW1101 FP8 MegaMoE

The Hygon backend exports `flaggems_vllm.megamoe_fp8` and
`flaggems_vllm.HygonFP8MegaMoEWorkspace`. The implementation targets one
BW1101 node with eight gfx938 devices, 48 contiguous physical experts per
rank, 5,120 hidden channels, 2,304 intermediate channels, and six routes per
token. All ranks use the same fixed bucket of 1–1,024 rows and a SwiGLU
clamp of 10. Initialize the process group and select the local device before
creating a workspace.

```python
import torch

from flaggems_vllm import HygonFP8MegaMoEWorkspace, megamoe_fp8

with HygonFP8MegaMoEWorkspace(hidden.shape[0], group=ep_group) as workspace:
    packed = workspace.prepare_weights(w1, w1_scale, w2, w2_scale)
    workspace.warmup(hidden, topk_ids, topk_weights, packed)
    out = megamoe_fp8(hidden, topk_ids, topk_weights, packed, workspace)
    torch.cuda.synchronize()
    if workspace.sync_status.item():
        raise RuntimeError("MegaMoE synchronization failed")
```

The launcher consumes contiguous BF16 hidden states, INT64 route IDs, and
FP32 route weights. Supply logical row-major FP8 E4M3FN weights and FP32
per-output-channel scales for packing. W1 starts with the gate rows, followed
by the up rows. The workspace reuses its output buffer. Copy it before the
next invocation if it must outlive that invocation. Keep the workspace and
packed weights live through Graph capture and replay, serialize invocations
on the workspace, and release the graph before collectively closing the
workspace.

Call `warmup` collectively for each bucket before its first invocation.
It compiles and loads the entry points before any rank begins waiting on
peer flags. Use the inputs and options that will be used by the launch.
When using multiple buckets in one process, create their workspaces and
warm them all before running the first graph.

## Compiler and tests

The implementation uses FlagTree Triton kernels for input quantization,
route discovery, peer reads, W1, SwiGLU and requantization, W2, and combine.
The W2 return path can use gfx938 inline assembly to store packed BF16
results to peer memory. HIP IPC maps the workspaces across ranks through
the installed `libamdhip64.so`, and device-side epochs advance on Graph replay.

Use stock FlagTree `0.7.0+hcu3.6` and set `AMDGCN_USE_BUFFER_OPS=0`
before starting the workers. The validation used the DTK Hygon runtime
and a single node with eight gfx938 devices.

```bash
AMDGCN_USE_BUFFER_OPS=0 python -m pytest -s tests/test_megamoe_fp8_hygon.py
AMDGCN_USE_BUFFER_OPS=0 python -m pytest -s benchmark/test_megamoe_fp8_hygon.py -k ep8
```

The functional test generates new inputs, weights and routes and samples
output rows against an independent quantization and expert math reference.
The benchmark requires the installed Hygon DeepGEMM build. It alternates two
graphs over identical input and logical weights, includes input preparation,
and reduces latency to the slowest rank for each pair. Allocation, weight
packing, graph capture and compilation happen outside the timing window.
