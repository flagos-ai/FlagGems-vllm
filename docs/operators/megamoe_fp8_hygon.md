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
warm them all before running the first graph. The DTK build used for
validation could stall when loading another specialization after replay.

## Compiler and tests

The low-latency wave-pull schedule covers T≤32. The physical M64 CTA
schedule covers T=33–256, including the intermediate buckets. The M128
schedule starts at T=257. The M64 and M128 paths quantize the W1
intermediate using a shared scale per 384 channels.

The kernel uses the FlagTree gfx938 TLE backend and
`triton.knobs.PipelineTransform`. For a compiler build without the latter,
the [FlagTree dependency patch](gfx938-pipeline-transform.patch) applies at
`55d6dff3a`. Build or install that compiler in the target environment.
The current lowering expects ordinary global loads, so set
`AMDGCN_USE_BUFFER_OPS=0` before starting the workers. DTK's `hipcc` must be
on `PATH` for the host IPC shim. The first workspace construction builds the
shim into the Triton cache.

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

The device implementation and linked IR are based on the frozen FlagTree
`srcstride` benchmark candidate (release manifest SHA-256
`1243396f44b783cd6f9072bbb4ffdec1b0b9414ae52dbcd6ab9195618926d74b`).
The LLVM IR files are generated helper bodies and declarations. Numbered
fragments concatenate in numeric order to form a single original body.
