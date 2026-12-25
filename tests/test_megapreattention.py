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

"""Platform-specific MegaPreAttention validation and benchmark."""

import flaggems_vllm

if flaggems_vllm.vendor_name == "hygon":
    """Independent torch oracle and Hygon layer3 test adapter (test-only).

    Oracle is derived from frozen NV PR #1007; it gathers original hidden shards
    and never reads candidate communication buffers or intermediate projections.
    """
    import hashlib
    import json
    import os
    import statistics
    import tempfile
    import time
    from dataclasses import dataclass, replace
    from datetime import timedelta
    from functools import partial
    from pathlib import Path
    from types import SimpleNamespace

    import pytest
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    import flaggems_vllm

    if flaggems_vllm.vendor_name != "hygon":
        pytest.skip("MegaPreAttention tests require Hygon", allow_module_level=True)

    pytestmark = pytest.mark.megapreattention

    BF16_ATOLS = (0.001, 0.002, 0.003, 0.004, 0.005)
    BF16_RTOL = 0.016

    @dataclass(frozen=True)
    class Config:
        num_q_heads: int
        num_kv_heads: int
        head_dim: int = 256
        rotary_dim: int = 64
        mrope_section: tuple[int, int, int] = (11, 11, 10)
        eps: float = 1e-6
        global_kv_heads: int = 2

        @property
        def q_size(self):
            return self.num_q_heads * self.head_dim

        @property
        def kv_size(self):
            return self.num_kv_heads * self.head_dim

        @property
        def packed_size(self):
            return 2 * (self.q_size + self.kv_size)

    @dataclass
    class Inputs:
        hidden: torch.Tensor
        weight: torch.Tensor
        positions: torch.Tensor
        q_norm: torch.Tensor
        k_norm: torch.Tensor
        rope: torch.Tensor
        cache: torch.Tensor
        slots: torch.Tensor
        scale: torch.Tensor
        group: object
        config: Config

    @dataclass
    class Output:
        query: torch.Tensor
        key: torch.Tensor
        value: torch.Tensor
        gate: torch.Tensor  # [tokens, local_q_heads, head_dim], possibly strided.
        workspace: tuple = ()

        def tensors(self):
            return self.query, self.key, self.value, self.gate

    def file_sha(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def tensor_sha(tensor):
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    def tensor_info(tensor):
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "sha256": tensor_sha(tensor),
        }

    def packed_weight(weights, dims, tp, rank):
        _, q_heads, kv_heads = dims
        qwidth = q_heads * 256 * 2 // tp
        kvwidth = max(1, kv_heads // tp) * 256
        kv_rank = rank // max(1, tp // kv_heads)
        kv_start = kv_rank * kvwidth
        return torch.cat(
            [
                weights["q_proj.weight"][rank * qwidth : (rank + 1) * qwidth],
                weights["k_proj.weight"][kv_start : kv_start + kvwidth],
                weights["v_proj.weight"][kv_start : kv_start + kvwidth],
            ]
        )

    class Dataset:
        """Portable replay loader. Load/allocate before warmup or graph capture."""

        def __init__(self, root):
            self.root = Path(root)
            self.manifest = json.loads((self.root / "manifest.json").read_text())
            if (
                file_sha(self.root / "extraction.json")
                != self.manifest["extraction_sha256"]
            ):
                raise ValueError("extraction.json hash mismatch")
            self.cases = {case["id"]: case for case in self.manifest["cases"]}
            self._checked = set()
            self._fixtures = {}
            self._shared = {}

        def _load(self, relative):
            path = self.root / relative
            info = self.manifest["files"][relative]
            if relative not in self._checked:
                if (
                    path.stat().st_size != info["bytes"]
                    or file_sha(path) != info["sha256"]
                ):
                    raise ValueError(f"File hash mismatch: {relative}")
            value = torch.load(path, map_location="cpu", weights_only=True)
            if relative not in self._checked:
                key = "weights" if "weights" in value else "tensors"
                for name, tensor in value[key].items():
                    if tensor_info(tensor) != info[key][name]:
                        raise ValueError(f"Tensor mismatch: {relative}:{name}")
                self._checked.add(relative)
            return value

        def load_rank(self, case_id, rank, device="cpu", group=None):
            case = self.cases[case_id]
            if not 0 <= rank < case["tp"]:
                raise ValueError("Rank outside case TP group")
            model = case["model"]
            model_info = self.manifest["models"][model]
            if model not in self._fixtures:
                self._fixtures[model] = self._load(model_info["fixture"])
            weights = self._fixtures[model]["weights"]
            rank_info = case["ranks"][rank]
            hidden = self._load(rank_info["inputs"])["tensors"]["hidden"]
            weight = packed_weight(weights, model_info["model_dims"], case["tp"], rank)
            if tensor_info(weight) != rank_info["packed_weight"]:
                raise ValueError("Packed weight mismatch")
            for name in (case["shared_inputs"], self.manifest["config"]["rope_file"]):
                if name not in self._shared:
                    self._shared[name] = self._load(name)["tensors"]
            shared = self._shared[case["shared_inputs"]]
            config = Config(
                case["local_q_heads"],
                case["local_kv_heads"],
                global_kv_heads=model_info["model_dims"][2],
            )
            return SimpleNamespace(
                hidden=hidden.to(device),
                weight=weight.to(device),
                positions=shared["positions"].to(device),
                slots=shared["slots"].to(device),
                q_norm=weights["q_norm.weight"].to(device),
                k_norm=weights["k_norm.weight"].to(device),
                rope=self._shared[self.manifest["config"]["rope_file"]]["rope"].to(
                    device
                ),
                cache=torch.full(
                    case["cache_shape"],
                    case["cache_initial_value"],
                    dtype=torch.bfloat16,
                    device=device,
                ),
                scale=torch.ones(1, device=device),
                group=group,
                config=config,
            )

    def independent_reference(inputs):
        """Oracle starts at original shards; never reads candidate scratch/results."""
        c, t = inputs.config, inputs.positions.shape[1]
        hidden = inputs.hidden.new_empty((t, inputs.hidden.shape[1]))
        dist.all_gather_into_tensor(hidden, inputs.hidden, group=inputs.group)
        qkv = hidden @ inputs.weight.t()
        qgate, key, value = qkv.split((2 * c.q_size, c.kv_size, c.kv_size), dim=-1)
        query, gate = qgate.view(t, c.num_q_heads, 2 * c.head_dim).chunk(2, dim=-1)
        frequency = torch.arange(c.rotary_dim // 2, device="cuda")
        axis = torch.zeros_like(frequency)
        axis[1 : 3 * c.mrope_section[1] : 3] = 1
        axis[2 : 3 * c.mrope_section[2] : 3] = 2
        position = inputs.positions[axis].t()
        cos = inputs.rope[position, frequency].float().unsqueeze(1)
        sin = inputs.rope[position, frequency + c.rotary_dim // 2].float().unsqueeze(1)

        def norm_rope(x, weight):
            x = x.float()
            normalized = (
                (
                    x
                    * torch.rsqrt(x.square().mean(-1, keepdim=True) + c.eps)
                    * (weight.float() + 1)
                )
                .to(torch.bfloat16)
                .float()
            )
            first, second = normalized[..., : c.rotary_dim].chunk(2, dim=-1)
            rotated = torch.cat(
                (first * cos - second * sin, second * cos + first * sin), dim=-1
            )
            return torch.cat((rotated, normalized[..., c.rotary_dim :]), dim=-1).to(
                torch.bfloat16
            )

        query = norm_rope(query, inputs.q_norm).reshape(t, c.q_size)
        key = norm_rope(key.view(t, c.num_kv_heads, c.head_dim), inputs.k_norm)
        valid = inputs.slots >= 0
        slots = inputs.slots[valid]
        block, offset = slots // inputs.cache.shape[2], slots % inputs.cache.shape[2]
        inputs.cache[block, :, offset, : c.head_dim] = key[valid]
        inputs.cache[block, :, offset, c.head_dim :] = value.view(
            t, c.num_kv_heads, c.head_dim
        )[valid]
        return Output(query, key.reshape(t, c.kv_size), value, gate)

    def changed(x, **kw):
        return SimpleNamespace(**{**vars(x), **kw})

    def implementation():
        from flaggems_vllm.runtime.backend._hygon.mega.megapreattention import api

        return api

    def candidate(x):
        c = x.config
        return Output(
            *implementation().megapreattention(
                x.hidden,
                x.weight,
                x.positions,
                x.q_norm,
                x.k_norm,
                x.rope,
                x.cache,
                x.slots,
                x.group,
                num_heads=c.num_q_heads * x.group.size(),
                num_kv_heads=c.global_kv_heads,
                head_dim=c.head_dim,
                rotary_dim=c.rotary_dim,
                mrope_section=c.mrope_section,
                eps=c.eps,
            )
        )

    def check_outputs(actual, expected, cache, reference_cache):
        errors = []
        for name, a, b in zip(
            ("query", "key", "value", "gate", "cache"),
            (*actual.tensors(), cache),
            (*expected.tensors(), reference_cache),
        ):
            if not torch.isfinite(a).all():
                raise AssertionError(f"{name}: nonfinite output")
            error = (a.float() - b.float()).abs()
            required_atol = (
                (error - BF16_RTOL * b.float().abs()).amax().clamp_min(0).item()
            )
            errors.append(
                {
                    "name": name,
                    "required_atol": required_atol,
                    "atol_passed": {
                        str(atol): required_atol <= atol for atol in BF16_ATOLS
                    },
                    "max_abs": error.max().item(),
                    "relative_rms": (
                        error.square().mean().sqrt()
                        / b.float().square().mean().sqrt().clamp_min(1e-12)
                    ).item(),
                }
            )
            torch.testing.assert_close(
                a,
                b,
                atol=BF16_ATOLS[-1],
                rtol=BF16_RTOL,
                msg=lambda msg: f"{name}: {msg}",
            )
        return errors

    def edge_inputs(x):
        t = x.positions.shape[1]
        pos = torch.stack(
            (
                torch.arange(t, device=x.hidden.device),
                torch.arange(t, device=x.hidden.device) * 2,
                torch.arange(t, device=x.hidden.device) * 3,
            )
        )
        backing = torch.empty((3, 2 * t), dtype=torch.int64, device=x.hidden.device)
        backing[:, ::2] = pos
        slots = torch.empty(2 * t, device=x.hidden.device, dtype=torch.int64)
        slots[::2] = torch.arange(t - 1, -1, -1, device=x.hidden.device)
        slots[::34] = -1
        b, h, n, d = x.cache.shape
        cache = torch.full(
            (n, h, b, d), 0.375, device=x.hidden.device, dtype=torch.bfloat16
        ).permute(2, 1, 0, 3)
        weight_storage = torch.empty(
            x.weight.numel() + 1, device=x.hidden.device, dtype=x.weight.dtype
        )
        weight = weight_storage[1:].view(x.weight.shape)
        weight.copy_(x.weight)
        hidden_storage = torch.empty(
            x.hidden.numel() + 1, device=x.hidden.device, dtype=x.hidden.dtype
        )
        hidden = hidden_storage[1:].view(x.hidden.shape)
        hidden.copy_(x.hidden)
        return changed(
            x,
            positions=backing[:, ::2],
            slots=slots[::2],
            cache=cache,
            hidden=hidden,
            weight=weight,
        )

    def check_contract(x):
        # These all fail before communicator creation/kernel launch.
        cases = {
            "fp32": changed(x, hidden=x.hidden.float()),
            "requires_grad": changed(x, weight=x.weight.clone().requires_grad_(True)),
            "strided_hidden": changed(
                x,
                hidden=torch.empty(
                    (x.hidden.shape[0], x.hidden.shape[1] * 2),
                    device=x.hidden.device,
                    dtype=x.hidden.dtype,
                )[:, ::2],
            ),
            "empty": changed(
                x, hidden=x.hidden[:0], positions=x.positions[:, :0], slots=x.slots[:0]
            ),
            "overlap_cache": changed(
                x, cache=x.cache.as_strided(x.cache.shape, (0, *x.cache.stride()[1:]))
            ),
            "bad_weight": changed(x, weight=x.weight[:-1]),
        }
        for label, bad in cases.items():
            try:
                candidate(bad)
            except (ValueError, NotImplementedError):
                pass
            else:
                raise AssertionError(f"accepted unsupported input: {label}")
        return list(cases)

    def distribution(samples):
        v = sorted(samples)

        def percentile(q):
            index = (len(v) - 1) * q
            i = int(index)
            return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (index - i)

        median = statistics.median(samples)
        span = (percentile(0.9) - percentile(0.1)) / median
        return dict(
            mean_ms=statistics.mean(samples),
            median_ms=median,
            span=span,
            stable=len(v) >= 10 and span <= 0.05,
        )

    def summarize_samples(ranks, names, iterations):
        """Average the slowest rank of each paired iteration."""
        metrics = {}
        for name in names:
            means = [statistics.mean(r["samples_ms"][name]) for r in ranks]
            rank_max = [
                max(r["samples_ms"][name][i] for r in ranks) for i in range(iterations)
            ]
            metrics[name] = dict(
                latency_ms=statistics.mean(rank_max),
                slowest_rank_mean_ms=max(means),
                rank_mean_ms=means,
                rank_max_distribution=distribution(rank_max),
            )
        return metrics

    def summarize_accuracy(reports):
        summary = {}
        for rows in reports:
            for row in rows:
                for rank in row["ranks"]:
                    for phase, errors in rank["errors"].items():
                        implementation = phase.split(":", 1)[0]
                        for error in errors:
                            key = f"{implementation}:{error['name']}"
                            value = summary.setdefault(
                                key,
                                {
                                    "max_abs": 0.0,
                                    "required_atol": 0.0,
                                    "atol_passed": {
                                        str(atol): True for atol in BF16_ATOLS
                                    },
                                },
                            )
                            for metric in ("max_abs", "required_atol"):
                                value[metric] = max(value[metric], error[metric])
                            for atol, passed in error["atol_passed"].items():
                                value["atol_passed"][atol] &= passed
        return summary

    def measure(calls, iterations, mode):
        from torch._dynamo.utils import counters
        from triton.runtime.jit import JITFunction

        original = JITFunction._do_compile
        compiled = []

        def tracked(*args, **kwargs):
            compiled.append(True)
            return original(*args, **kwargs)

        before = dict(counters["stats"])
        JITFunction._do_compile = tracked
        samples = {name: [] for name in calls}
        try:
            names = list(calls)
            for i in range(iterations):
                for name in names[i % len(names) :] + names[: i % len(names)]:
                    dist.barrier()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    begin = time.perf_counter_ns()
                    start.record()
                    calls[name]()
                    end.record()
                    end.synchronize()
                    elapsed = (
                        (time.perf_counter_ns() - begin) / 1e6
                        if mode == "operator"
                        else start.elapsed_time(end)
                    )
                    samples[name].append(elapsed)
        finally:
            JITFunction._do_compile = original
        assert not compiled, "measurement triggered Triton JIT"
        assert before == dict(
            counters["stats"]
        ), "measurement triggered Dynamo compilation"
        return samples

    def _check_growth(x):
        impl = implementation()
        tp = x.group.size()
        small_t = 128 * tp
        small = changed(
            x,
            hidden=x.hidden[:128],
            positions=x.positions[:, :small_t],
            slots=x.slots[:small_t],
            cache=torch.full_like(x.cache, 0.375),
        )
        candidate(small)
        candidate(x)
        assert not impl._retired
        impl.clear_megapreattention_cache()
        candidate(small)
        dist.barrier()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = candidate(small)
        # Creating the larger generation must preserve the captured smaller one.
        candidate(x)
        dist.barrier()
        torch.cuda.synchronize()
        oracle_cache = torch.full_like(small.cache, 0.375)
        expected = independent_reference(changed(small, cache=oracle_cache))
        small.cache.fill_(0.375)
        graph.replay()
        torch.cuda.synchronize()
        check_outputs(out, expected, small.cache, oracle_cache)
        graph.reset()
        assert len(impl._retired) == 1
        irregular_t = 384 * tp
        irregular = changed(
            x,
            hidden=x.hidden[:384],
            positions=x.positions[:, :irregular_t],
            slots=x.slots[:irregular_t],
            cache=torch.full_like(x.cache, 0.375),
        )
        ref_cache = torch.full_like(x.cache, 0.375)
        expected = independent_reference(changed(irregular, cache=ref_cache))
        out = candidate(irregular)
        torch.cuda.synchronize()
        check_outputs(out, expected, irregular.cache, ref_cache)

    def _worker(
        rank,
        tp,
        directory,
        root,
        case_ids,
        mode,
        warmup,
        iterations,
        check_only,
        edge,
        rope_parameters,
        check_baseline=False,
    ):
        import faulthandler

        torch.set_num_threads(4)
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=tp,
            init_method=f"file://{directory}/rdzv",
            device_id=torch.device("cuda", rank),
            timeout=timedelta(seconds=180),
        )
        data = Dataset(root)
        reports = []
        impl = implementation()
        try:
            for case_id in case_ids:
                faulthandler.dump_traceback_later(600, exit=True)
                x = data.load_rank(case_id, rank, f"cuda:{rank}", dist.group.WORLD)
                print(rank, case_id, "loaded", flush=True)
                if rope_parameters:
                    x = changed(x, config=replace(x.config, **rope_parameters))
                if edge:
                    x = edge_inputs(x)
                oracle_cache = torch.full_like(x.cache, 0.375)
                expected = independent_reference(changed(x, cache=oracle_cache))
                print(rank, "oracle ready", flush=True)
                if check_only:
                    with torch.cuda.device((rank + 1) % tp):
                        actual = candidate(x)
                        assert torch.cuda.current_device() == (rank + 1) % tp
                else:
                    actual = candidate(x)
                torch.cuda.synchronize()
                print(rank, "candidate ready", flush=True)
                errors = {
                    "megapreattention:initial": check_outputs(
                        actual, expected, x.cache, oracle_cache
                    )
                }
                functions = {"megapreattention": candidate}
                sources = {"megapreattention": x}
                baseline_meta = None
                native = None
                if not check_only or check_baseline:
                    from benchmark.test_megapreattention import NativeWindow

                    native = NativeWindow(x)
                    sources["native"] = changed(
                        x, cache=torch.full_like(x.cache, 0.375)
                    )
                    functions["native"] = native
                    baseline_meta = native.evidence
                    result = native(sources["native"])
                    torch.cuda.synchronize()
                    errors["native:initial"] = check_outputs(
                        result,
                        expected,
                        native.cache_for_check(sources["native"]),
                        oracle_cache,
                    )
                dist.barrier()
                for _ in range(warmup):
                    for name, f in functions.items():
                        f(sources[name])
                dist.barrier()
                torch.cuda.synchronize()
                print(rank, "warmup ready", flush=True)
                graphs, outputs, calls = {}, {}, {}
                if mode == "cudagraph":
                    for name, f in functions.items():
                        dist.barrier()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            outputs[name] = f(sources[name])
                        graphs[name] = graph
                        calls[name] = graph.replay
                else:
                    calls = {
                        name: partial(functions[name], sources[name])
                        for name in functions
                    }
                print(rank, "capture ready", flush=True)
                saved_hidden = x.hidden.clone()
                for factor in (-0.75, -1.25):
                    x.hidden.mul_(factor)
                    oracle_cache.fill_(0.375)
                    expected = independent_reference(changed(x, cache=oracle_cache))
                    for w in impl._windows.values():
                        w.buffer.fill_(float("nan"))
                    for name in functions:
                        sources[name].cache.fill_(0.375)
                        if name == "native":
                            native.reset_cache(sources[name])
                        if mode == "cudagraph":
                            calls[name]()
                            result = outputs[name]
                        else:
                            result = functions[name](sources[name])
                        torch.cuda.synchronize()
                        errors[f"{name}:hidden_scale={factor}"] = check_outputs(
                            result,
                            expected,
                            (
                                native.cache_for_check(sources[name])
                                if name == "native"
                                else sources[name].cache
                            ),
                            oracle_cache,
                        )
                x.hidden.copy_(saved_hidden)
                del saved_hidden
                print(rank, "changed input ready", flush=True)
                rejected = check_contract(x) if check_only else []
                samples = {} if check_only else measure(calls, iterations, mode)
                record = {
                    "rank": rank,
                    "errors": errors,
                    "rejected": rejected,
                    "samples_ms": samples,
                    "resources": [w.resources for w in impl._windows.values()],
                }
                ranks = [None] * tp
                dist.all_gather_object(ranks, record)
                metrics = (
                    {}
                    if check_only
                    else summarize_samples(ranks, functions, iterations)
                )
                reports.append(
                    dict(
                        case=case_id,
                        correctness_passed=True,
                        measurement_jit_free=None if check_only else True,
                        mode=mode,
                        timing="wall_ms" if mode == "operator" else "device_ms",
                        rank_aggregation="mean_iteration_rank_max",
                        accuracy=dict(
                            atol=BF16_ATOLS[-1],
                            rtol=BF16_RTOL,
                            profile_atols=BF16_ATOLS,
                        ),
                        edge=edge,
                        baseline=baseline_meta,
                        metrics=metrics,
                        ranks=ranks,
                    )
                )
                for graph in graphs.values():
                    graph.reset()
                outputs.clear()
                graphs.clear()
                calls.clear()
                torch.cuda.synchronize()
                dist.barrier()
                impl.clear_megapreattention_cache()
                if check_only and case_id.endswith("_t4096"):
                    _check_growth(x)
                    impl.clear_megapreattention_cache()
                if rank == 0:
                    print(
                        json.dumps(
                            {"case": case_id, "correctness": "pass", "metrics": metrics}
                        ),
                        flush=True,
                    )
                del x, sources, functions, expected, actual
            if rank == 0:
                (Path(directory) / "report.json").write_text(
                    json.dumps(reports, indent=2)
                )
        finally:
            faulthandler.cancel_dump_traceback_later()
            dist.destroy_process_group()

    def run_distributed(
        tp,
        case_ids,
        *,
        root=None,
        mode="cudagraph",
        warmup=3,
        iterations=10,
        rounds=1,
        check_only=True,
        edge=False,
        rope_parameters=None,
        check_baseline=False,
    ):
        root = root or os.environ.get(
            "MEGAPREATTENTION_DATA",
            "/data/lixichen/megapreattention_data/layer3_nv_20261027_v1",
        )
        if check_baseline and (not check_only or edge):
            raise ValueError(
                "baseline preflight requires check_only and the manifest layout"
            )
        if edge and not check_only:
            raise ValueError(
                "edge layouts are accuracy-only; benchmark uses the manifest layout"
            )
        reports = []
        for _ in range(rounds):
            with tempfile.TemporaryDirectory(prefix="megapreattention-hy-") as d:
                context = mp.spawn(
                    _worker,
                    args=(
                        tp,
                        d,
                        root,
                        list(case_ids),
                        mode,
                        warmup,
                        iterations,
                        check_only,
                        edge,
                        rope_parameters,
                        check_baseline,
                    ),
                    nprocs=tp,
                    join=False,
                )
                deadline = time.monotonic() + max(600, 600 * len(case_ids))
                try:
                    while not context.join(timeout=1):
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "MegaPreAttention workers exceeded timeout"
                            )
                    reports.append(json.loads((Path(d) / "report.json").read_text()))
                finally:
                    for p in context.processes:
                        if p.is_alive():
                            p.terminate()
                    for p in context.processes:
                        p.join(timeout=5)
                        if p.is_alive():
                            p.kill()
                            p.join(timeout=5)
        summary = {}
        if not check_only:
            for i, case_id in enumerate(case_ids):
                values = {
                    name: statistics.mean(
                        r[i]["metrics"][name]["latency_ms"] for r in reports
                    )
                    for name in ("native", "megapreattention")
                }
                values["speedup"] = values["native"] / values["megapreattention"]
                values["stable_all_rounds"] = all(
                    r[i]["metrics"][n]["rank_max_distribution"]["stable"]
                    for r in reports
                    for n in ("native", "megapreattention")
                )
                summary[case_id] = values
        if check_only:
            print(
                json.dumps(
                    {
                        "accuracy_summary": summarize_accuracy(reports),
                        "tp": tp,
                        "edge": edge,
                    }
                ),
                flush=True,
            )
        return dict(
            correctness_passed=True,
            tp=tp,
            rounds=rounds,
            rank_aggregation="mean_iteration_rank_max",
            summary=summary,
            reports=reports,
        )

    def pytest_generate_tests(metafunc):
        if "tp" in metafunc.fixturenames:
            metafunc.parametrize(
                "tp", [2] if metafunc.config.getoption("--quick") else [2, 4]
            )

    def require_hygon(tp):
        if not torch.version.hip or torch.cuda.device_count() < tp:
            pytest.skip(f"requires {tp} Hygon GPUs")
        root = os.environ.get(
            "MEGAPREATTENTION_DATA",
            "/data/lixichen/megapreattention_data/layer3_nv_20261027_v1",
        )
        if not Path(root, "manifest.json").exists():
            pytest.skip("layer3 dataset unavailable")
        return root

    def test_megapreattention_exports():
        import flaggems_vllm
        from flaggems_vllm import ops

        impl = implementation()
        assert flaggems_vllm.megapreattention is impl.megapreattention
        assert ops.megapreattention is impl.megapreattention
        assert callable(impl.clear_megapreattention_cache)
        assert not hasattr(flaggems_vllm, "clear_megapreattention_cache")
        assert not hasattr(ops, "clear_megapreattention_cache")

    @pytest.mark.parametrize("edge", [False, True])
    def test_megapreattention(tp, edge, request):
        root = require_hygon(tp)
        tokens = (
            (4096,)
            if request.config.getoption("--quick") or edge
            else (4096, 8192, 16384, 32768)
        )
        cases = [
            f"{m}_tp{tp}_t{t}"
            for m in ("Qwen3.6-35B-A3B", "Qwen3.6-27B")
            for t in tokens
        ]
        result = run_distributed(
            tp,
            cases,
            root=root,
            edge=edge,
            check_baseline=not edge,
            mode="cudagraph",
            check_only=True,
            rounds=1,
            warmup=3,
        )
        assert result["correctness_passed"]

    @pytest.mark.parametrize("sections,eps", [((16, 8, 8), 1e-5), ((8, 12, 12), 1e-4)])
    def test_megapreattention_rope_parameters(sections, eps):
        root = require_hygon(2)
        result = run_distributed(
            2,
            ["Qwen3.6-35B-A3B_tp2_t4096"],
            root=root,
            edge=True,
            check_only=True,
            rounds=1,
            warmup=2,
            rope_parameters=dict(mrope_section=sections, eps=eps),
        )
        assert result["correctness_passed"]

    def test_megapreattention_rank_aggregation():
        ranks = [
            {"samples_ms": {"native": [1.0, 3.0], "megapreattention": [2.0, 2.0]}},
            {"samples_ms": {"native": [3.0, 1.0], "megapreattention": [2.0, 2.0]}},
        ]
        metrics = summarize_samples(ranks, ("native", "megapreattention"), 2)
        assert metrics["native"]["latency_ms"] == 3.0
        assert metrics["native"]["slowest_rank_mean_ms"] == 2.0
        assert metrics["megapreattention"]["latency_ms"] == 2.0

    def test_megapreattention_accuracy_tolerances():
        reference = torch.zeros(4, dtype=torch.bfloat16)
        small_error = torch.full_like(reference, 0.00390625)
        errors = check_outputs(
            Output(*([small_error] * 4)),
            Output(*([reference] * 4)),
            small_error,
            reference,
        )
        assert all(
            value["atol_passed"]
            == {
                "0.001": False,
                "0.002": False,
                "0.003": False,
                "0.004": True,
                "0.005": True,
            }
            for value in errors
        )
        large_error = torch.full_like(reference, 0.01)
        with pytest.raises(AssertionError):
            check_outputs(
                Output(*([large_error] * 4)),
                Output(*([reference] * 4)),
                large_error,
                reference,
            )

    def test_megapreattention_address_offsets():
        if not torch.version.hip or not torch.cuda.is_available():
            pytest.skip("requires a Hygon GPU")
        import triton
        import triton.language as tl

        from flaggems_vllm.runtime.backend._hygon.mega.megapreattention.megapreattention_kernel import (
            _row_offset as row_offset,
        )

        @triton.jit
        def offsets_kernel(rows, strides, columns, output, BLOCK: tl.constexpr):
            i = tl.arange(0, BLOCK)
            row = tl.load(rows + i)
            stride = tl.load(strides + i)
            column = tl.load(columns + i)
            tl.store(output + i, row_offset(row, stride, column))

        rows = torch.tensor(
            [0, 1, 8191, 8192, 32767, 1048575, 2147483647, -1],
            dtype=torch.int32,
            device="cuda",
        )
        strides = torch.tensor(
            [327680, 327680, 327680, 327680, 655360, 5120, 5120, 5120],
            dtype=torch.int32,
            device="cuda",
        )
        columns = torch.tensor(
            [0, 1023, 1023, 0, 511, 255, 1023, 7],
            dtype=torch.int32,
            device="cuda",
        )
        actual = torch.empty(8, dtype=torch.int64, device="cuda")
        offsets_kernel[(1,)](rows, strides, columns, actual, BLOCK=8)
        expected = rows.long() * strides.long() + columns.long()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

else:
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

    """Distributed accuracy, Graph replay and shared synthetic benchmark inputs."""

    import ctypes
    import hashlib
    import json
    import os
    import tempfile
    import time
    import weakref
    from contextlib import contextmanager
    from dataclasses import dataclass, replace
    from datetime import timedelta
    from functools import partial
    from importlib import import_module
    from pathlib import Path

    import pytest
    import torch
    import torch.distributed as dist
    import triton
    import triton.language as tl

    import flaggems_vllm

    from . import conftest as cfg
    from .accuracy_utils import gems_assert_close, to_reference

    pytestmark = pytest.mark.megapreattention

    @dataclass(frozen=True)
    class Config:
        num_q_heads: int
        num_kv_heads: int
        head_dim: int = 256
        rotary_dim: int = 64
        mrope_section: tuple[int, int, int] = (11, 11, 10)
        eps: float = 1e-6
        global_kv_heads: int = 2
        mrope_mode: str = "qwen"

        @property
        def q_size(self):
            return self.num_q_heads * self.head_dim

        @property
        def kv_size(self):
            return self.num_kv_heads * self.head_dim

        @property
        def packed_size(self):
            return 2 * (self.q_size + self.kv_size)

    @dataclass
    class Inputs:
        hidden: torch.Tensor
        weight: torch.Tensor
        positions: torch.Tensor
        q_norm: torch.Tensor
        k_norm: torch.Tensor
        rope: torch.Tensor
        cache: torch.Tensor
        slots: torch.Tensor
        scale: torch.Tensor
        group: object
        config: Config

    @dataclass
    class Output:
        query: torch.Tensor
        key: torch.Tensor
        value: torch.Tensor
        gate: torch.Tensor  # [tokens, local_q_heads, head_dim], possibly strided.
        workspace: tuple = ()

        def tensors(self):
            return self.query, self.key, self.value, self.gate

    def make_synthetic_weights(model_dims, head_dim, dtype=torch.bfloat16):
        hidden_size, q_heads, kv_heads = model_dims
        generator = torch.Generator().manual_seed(20261010)
        return {
            "q_proj.weight": torch.randn(
                2 * q_heads * head_dim,
                hidden_size,
                generator=generator,
                dtype=dtype,
            )
            * 0.02,
            "k_proj.weight": torch.randn(
                kv_heads * head_dim, hidden_size, generator=generator, dtype=dtype
            )
            * 0.02,
            "v_proj.weight": torch.randn(
                kv_heads * head_dim, hidden_size, generator=generator, dtype=dtype
            )
            * 0.02,
            "q_norm.weight": torch.randn(head_dim, generator=generator, dtype=dtype)
            * 0.1,
            "k_norm.weight": torch.randn(head_dim, generator=generator, dtype=dtype)
            * 0.1,
        }

    def load_fixture_weights(path, model_dims, head_dim, dtype=torch.bfloat16):
        hidden_size, q_heads, kv_heads = model_dims
        if path is not None:
            fixture = torch.load(path, map_location="cpu", weights_only=True)
            for name, tensor in fixture["weights"].items():
                digest = hashlib.sha256(
                    tensor.contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest()
                assert digest == fixture["metadata"]["weight_sha256"][name]
            expected = {
                "q_proj.weight": (2 * q_heads * head_dim, hidden_size),
                "k_proj.weight": (kv_heads * head_dim, hidden_size),
                "v_proj.weight": (kv_heads * head_dim, hidden_size),
                "q_norm.weight": (head_dim,),
                "k_norm.weight": (head_dim,),
            }
            for name, shape in expected.items():
                if tuple(fixture["weights"][name].shape) != shape:
                    raise ValueError(
                        f"fixture {name} does not match model dimensions {model_dims}"
                    )
            return fixture["weights"]
        return make_synthetic_weights(model_dims, head_dim, dtype)

    def run_candidate(inputs, **overrides):
        if flaggems_vllm.vendor_name in ("thead", "metax", "mthreads"):
            megapreattention = flaggems_vllm.megapreattention
            if flaggems_vllm.vendor_name == "thead":
                overrides.setdefault("mrope_mode", inputs.config.mrope_mode)
        else:
            from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megapreattention import (
                megapreattention,
            )

        c = inputs.config
        kwargs = dict(
            num_heads=c.num_q_heads * inputs.group.size(),
            num_kv_heads=c.global_kv_heads,
            head_dim=c.head_dim,
            rotary_dim=c.rotary_dim,
            mrope_section=c.mrope_section,
            eps=c.eps,
        )
        kwargs.update(overrides)
        return Output(
            *megapreattention(
                inputs.hidden,
                inputs.weight,
                inputs.positions,
                inputs.q_norm,
                inputs.k_norm,
                inputs.rope,
                inputs.cache,
                inputs.slots,
                inputs.group,
                **kwargs,
            )
        )

    def make_ascend_cache(cache):
        blocks, heads, block_size, width = cache.shape
        return cache.new_full((2, blocks, block_size, heads, width // 2), 0.375)

    def logical_ascend_cache(cache):
        # Convert to the reference layout outside the timing window.
        return torch.cat((cache[0], cache[1]), dim=-1).transpose(1, 2)

    class AscendCandidateWindow:
        """Same inputs and native cache layout as the frozen baseline."""

        def __init__(self, inputs, *, capacity=None, runtime=None):
            from flaggems_vllm.runtime.backend._ascend.ops.megapreattention import (
                MegaPreAttentionRuntime,
                MegaPreAttentionWorkspace,
            )

            self.runtime = runtime or MegaPreAttentionRuntime(
                inputs.hidden, inputs.group, capacity=capacity
            )
            self.workspace = MegaPreAttentionWorkspace(
                self.runtime,
                inputs.weight.shape[0],
                rotary_dim=inputs.config.rotary_dim,
            )
            self.cache = make_ascend_cache(inputs.cache)

        def __call__(self, inputs):
            c = inputs.config
            return Output(
                *self.workspace(
                    inputs.hidden,
                    inputs.weight,
                    inputs.positions,
                    inputs.q_norm,
                    inputs.k_norm,
                    inputs.rope,
                    self.cache,
                    inputs.slots,
                    inputs.group,
                    num_heads=c.num_q_heads * inputs.group.size(),
                    num_kv_heads=c.global_kv_heads,
                    head_dim=c.head_dim,
                    rotary_dim=c.rotary_dim,
                    mrope_section=c.mrope_section,
                    eps=c.eps,
                )
            )

        def logical_cache(self):
            return logical_ascend_cache(self.cache)

    def make_inputs(
        tokens,
        tp,
        rank,
        *,
        edge=False,
        model_dims=(2048, 16, 2),
        head_dim=256,
        rotary_dim=64,
        mrope_section=(11, 11, 10),
        eps=1e-6,
        mrope_mode="qwen",
        device="cuda",
        fixture_path=None,
        multimodal=False,
        dtype=torch.bfloat16,
    ):
        musa = torch.device(device).type == "musa"
        hidden_size, q_heads, kv_heads = model_dims
        config = Config(
            q_heads // tp,
            max(1, kv_heads // tp),
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            mrope_section=tuple(mrope_section),
            eps=eps,
            global_kv_heads=kv_heads,
            mrope_mode=mrope_mode,
        )
        weights = load_fixture_weights(fixture_path, model_dims, head_dim, dtype)
        qwidth = q_heads * head_dim * 2 // tp
        kv_rank = rank // max(1, tp // kv_heads)
        kv_start = kv_rank * config.kv_size
        local = torch.cat(
            (
                weights["q_proj.weight"][rank * qwidth : (rank + 1) * qwidth],
                weights["k_proj.weight"][kv_start : kv_start + config.kv_size],
                weights["v_proj.weight"][kv_start : kv_start + config.kv_size],
            )
        ).to(device)
        rng_device = "cpu" if musa else device
        generator = torch.Generator(device=rng_device).manual_seed(
            20261010 + rank + tokens
        )
        hidden = (
            torch.randn(
                (tokens // tp, hidden_size),
                dtype=dtype,
                device=rng_device,
                generator=generator,
            )
            * 0.05
        ).to(device)
        position_base = torch.arange(tokens, device=device, dtype=torch.int64)
        positions = position_base.repeat(3, 1)
        slots = position_base.clone()
        if edge and flaggems_vllm.vendor_name == "thead" and rank == 0:
            storage = hidden.new_empty(hidden.numel() + 1)
            shifted = storage[1:].view_as(hidden)
            shifted.copy_(hidden)
            hidden = shifted
        if multimodal:
            positions[1].add_(13)
            positions[2].add_(29)
        if edge:
            storage = torch.empty((3, tokens + 7), device=device, dtype=torch.int64)
            positions = storage[:, :tokens]
            positions[0], positions[1], positions[2] = (
                position_base,
                position_base + 13,
                position_base + 29,
            )
            slot_storage = torch.empty(tokens * 2, device=device, dtype=torch.int64)
            slots = slot_storage[::2]
            slots.copy_(position_base * 2 + 15)
            slots[-1] = -1
        count = tokens * 2 + 128 if edge else tokens + 128
        blocks = (count + 127) // 128
        cache_shape = (
            (128, config.num_kv_heads, blocks, 2 * head_dim)
            if edge
            else (blocks, config.num_kv_heads, 128, 2 * head_dim)
        )
        cache = torch.full(cache_shape, 0.375, device=device, dtype=dtype)
        if edge:
            cache = cache.permute(2, 1, 0, 3)
        ascend = hidden.device.type == "npu"
        metax = flaggems_vllm.vendor_name == "metax"
        if musa:
            # Keep the MUSA correctness suite independent of the vLLM wheel.
            frequency = 1.0e7 ** (-torch.arange(0, rotary_dim, 2) / rotary_dim)
            angles = torch.arange(tokens + 32)[:, None] * frequency
            rope = None
            cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(
                device=device, dtype=dtype
            )
        elif metax or ascend:
            from vllm.model_executor.layers.rotary_embedding.mrope import (
                MRotaryEmbedding,
            )

            max_position = 262144 if metax else tokens + (29 if edge else 0)
            rope = MRotaryEmbedding(
                head_dim,
                rotary_dim,
                max_position,
                1.0e7,
                True,
                dtype,
                mrope_section=list(mrope_section),
                mrope_interleaved=True,
            )
        else:
            from vllm.model_executor.layers.rotary_embedding import get_rope

            rope = get_rope(
                head_dim,
                tokens + 29,
                is_neox_style=True,
                rope_parameters={
                    "rope_type": (
                        "openpangu" if mrope_mode == "interleaved" else "default"
                    ),
                    "rope_theta": 1.0e7,
                    "partial_rotary_factor": rotary_dim / head_dim,
                    "mrope_section": list(mrope_section),
                    "mrope_interleaved": True,
                },
                dtype=dtype,
            )
            # Keep vLLM's native axis selection and match the kernels' FP32
            # intermediates rather than rounding both rotation products to BF16.
            rope.apply_rotary_emb.enable_fp32_compute = True
        if rope is not None:
            cos_sin_cache = rope.cos_sin_cache = rope.cos_sin_cache.to(
                device, dtype=None if ascend else dtype
            )
        inputs = Inputs(
            hidden,
            local,
            positions,
            weights["q_norm.weight"].to(device),
            weights["k_norm.weight"].to(device),
            cos_sin_cache,
            cache,
            slots,
            torch.ones(1, device=device),
            dist.group.WORLD,
            config,
        )
        return inputs, rope

    def independent_reference(inputs, rope, reference_group=None):
        """Oracle starts at original shards; never reads candidate scratch/results."""
        t = inputs.positions.shape[1]
        if reference_group is None:
            hidden = inputs.hidden.new_empty((t, inputs.hidden.shape[1]))
            dist.all_gather_into_tensor(hidden, inputs.hidden, group=inputs.group)
        else:
            shards = [None] * inputs.group.size()
            dist.all_gather_object(shards, inputs.hidden.cpu(), group=reference_group)
            hidden = torch.cat(shards).to(inputs.hidden.device)
        qkv = hidden @ inputs.weight.t()
        return _reference_postprocess(inputs, rope, qkv)

    def _ascend_norm_rope(inputs, query, key):
        c, t = inputs.config, inputs.positions.shape[1]
        frequency = torch.arange(c.rotary_dim // 2, device=query.device)
        axis = torch.zeros_like(frequency)
        axis[1 : 3 * c.mrope_section[1] : 3] = 1
        axis[2 : 3 * c.mrope_section[2] : 3] = 2
        position = inputs.positions[axis].t()
        cos = inputs.rope[position, frequency].float().unsqueeze(1)
        sin = inputs.rope[position, frequency + c.rotary_dim // 2].float().unsqueeze(1)

        def norm_rope(x, weight):
            x = x.float()
            # A2 rounds gamma to BF16 and keeps norm and MRoPE in FP32.
            normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + c.eps)
            normalized = normalized * (weight + 1).float()
            first, second = normalized[..., : c.rotary_dim].chunk(2, dim=-1)
            rotated = torch.cat(
                (first * cos - second * sin, second * cos + first * sin), dim=-1
            )
            return torch.cat((rotated, normalized[..., c.rotary_dim :]), dim=-1).to(
                torch.bfloat16
            )

        query = norm_rope(query, inputs.q_norm).reshape(t, c.q_size)
        key = norm_rope(key.view(t, c.num_kv_heads, c.head_dim), inputs.k_norm)
        return query, key

    def _reference_postprocess(inputs, rope, qkv, *, round_norm=True):
        c, t = inputs.config, inputs.positions.shape[1]
        qgate, key, value = qkv.split((2 * c.q_size, c.kv_size, c.kv_size), dim=-1)
        query, gate = qgate.view(t, c.num_q_heads, 2 * c.head_dim).chunk(2, dim=-1)

        def normalize(x, weight):
            x = x.float()
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + c.eps)
            x = x * (weight.float() + 1)
            # The vLLM MUSA fused path rounds only after rotary.
            return x.to(inputs.hidden.dtype) if round_norm else x

        if qkv.device.type == "npu":
            query, key = _ascend_norm_rope(inputs, query, key)
        else:
            query = normalize(query, inputs.q_norm).reshape(t, c.q_size)
            key = normalize(key.view(t, c.num_kv_heads, c.head_dim), inputs.k_norm)
            if flaggems_vllm.vendor_name in ("metax", "mthreads"):
                frequency = torch.arange(c.rotary_dim // 2, device=query.device)
                axis = torch.zeros_like(frequency)
                axis[1 : 3 * c.mrope_section[1] : 3] = 1
                axis[2 : 3 * c.mrope_section[2] : 3] = 2
                position = inputs.positions[axis].t()
                cosine = inputs.rope[position, frequency].unsqueeze(1)
                sine = inputs.rope[position, frequency + c.rotary_dim // 2].unsqueeze(1)

                def rotate(x):
                    heads = x.reshape(t, -1, c.head_dim)
                    if x.device.type == "musa":
                        heads = heads.float()
                    first, second = heads[..., : c.rotary_dim].chunk(2, dim=-1)
                    return (
                        torch.cat(
                            (
                                first * cosine - second * sine,
                                second * cosine + first * sine,
                                heads[..., c.rotary_dim :],
                            ),
                            dim=-1,
                        )
                        .reshape_as(x)
                        .to(inputs.hidden.dtype)
                    )

                query, key = rotate(query), rotate(key)
            else:
                # The OpenPangu subclass overrides forward, while Qwen supplies forward_native.
                apply_rope = (
                    rope.forward
                    if c.mrope_mode == "interleaved"
                    else rope.forward_native
                )
                query, key = apply_rope(inputs.positions, query, key)
        valid = inputs.slots >= 0
        slots = inputs.slots[valid]
        block, offset = slots // inputs.cache.shape[2], slots % inputs.cache.shape[2]
        inputs.cache[block, :, offset, : c.head_dim] = key[valid]
        inputs.cache[block, :, offset, c.head_dim :] = value.view(
            t, c.num_kv_heads, c.head_dim
        )[valid]
        return Output(query, key.reshape(t, c.kv_size), value, gate, (qkv,))

    # Keep the repository BF16 relative tolerance and bound near-zero differences.
    BF16_ATOL = 1e-2

    def check_outputs(actual, expected, actual_cache, expected_cache):
        dtype = expected_cache.dtype
        atol = {torch.bfloat16: BF16_ATOL, torch.float16: 2e-3, torch.float32: 1e-4}[
            dtype
        ]
        if actual.query.device.type == "npu":
            atol = 0.03
        for a, b in zip(actual.tensors(), expected.tensors()):
            gems_assert_close(a, to_reference(b), dtype, atol=atol)
            assert torch.isfinite(a).all()
        gems_assert_close(actual_cache, to_reference(expected_cache), dtype, atol=atol)

    METAX_OP_MODULE = "flaggems_vllm.runtime.backend._metax.ops.megapreattention"

    def _check_metax_panel_workspace(workspace, hidden, tp):
        rows, width = hidden.shape
        assert workspace.capacity == rows and workspace.panel_state is not None
        # TP2 uses four producers, TP4/8 use eight. A partial final slot only
        # needs its valid rows. Panel row sizes are multiples of 128 bytes.
        ring_rows = min(rows, 2 * (4 if tp == 2 else 8) * 128)
        ring_bytes = (tp - 1) * ring_rows * width * hidden.element_size()
        assert workspace.data_words * 4 == ring_bytes
        payload = (tp - 1) * hidden.nbytes
        allocated = sum(
            t.nbytes for t in vars(workspace).values() if isinstance(t, torch.Tensor)
        )
        # Allow 1 MiB for padding, signals and metadata in the growth cases.
        assert workspace.allocation.nbytes < ring_bytes + 1024**2
        assert payload <= allocated < payload + ring_bytes + 1024**2

    @torch.inference_mode()
    def _metax_worker(
        rank,
        tp,
        tokens,
        mode,
        iterations,
        warmup,
        edge,
        check_only,
        directory,
        model_dims,
        kernel_config,
        *,
        baseline_only,
        larger_tokens,
    ):
        from vllm.config import VllmConfig
        from vllm.config.vllm import set_current_vllm_config
        from vllm.platforms import current_platform

        from benchmark.test_megapreattention import (
            MetaXNativeWindow,
            measure_window,
            summarize_samples,
        )

        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=tp,
            init_method=f"file://{directory}/rdzv",
            timeout=timedelta(seconds=180),
        )
        graphs, outputs, calls = {}, {}, {}
        impl = None
        try:
            assert current_platform.device_name == "maca"
            assert not current_platform.is_cuda()
            vllm_config = VllmConfig()
            vllm_config.kernel_config.ir_op_priority.set_default()
            with set_current_vllm_config(vllm_config):
                source, rope = make_inputs(
                    tokens, tp, rank, edge=edge, model_dims=model_dims, **kernel_config
                )
                functions = {"native": MetaXNativeWindow(source, rope)}
                if not baseline_only:
                    impl = import_module(METAX_OP_MODULE)
                    assert flaggems_vllm.megapreattention is impl.megapreattention
                    functions["megapreattention"] = run_candidate
                names = list(functions)
                inputs = {
                    name: replace(source, cache=torch.full_like(source.cache, 0.375))
                    for name in names
                }
                oracle = replace(source, cache=torch.full_like(source.cache, 0.375))

                def check(results):
                    oracle.cache.fill_(0.375)
                    expected = independent_reference(oracle, rope)
                    native = results["native"]
                    native_cache = inputs["native"].cache
                    check_outputs(native, expected, native_cache, oracle.cache)
                    if not baseline_only:
                        candidate = results["megapreattention"]
                        cache = inputs["megapreattention"].cache
                        check_outputs(candidate, expected, cache, oracle.cache)
                        check_outputs(candidate, native, cache, native_cache)

                check({name: functions[name](inputs[name]) for name in names})
                for _ in range(warmup):
                    for name in names:
                        functions[name](inputs[name])
                torch.cuda.synchronize()
                for name in names:
                    call = partial(functions[name], inputs[name])
                    if mode == "cudagraph":
                        dist.barrier()
                        torch.cuda.synchronize()
                        graphs[name] = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graphs[name]):
                            outputs[name] = call()
                        calls[name] = graphs[name].replay
                    else:
                        calls[name] = call

                if larger_tokens is not None:
                    # Force growth before replaying the original graph with new inputs.
                    old = weakref.ref(next(iter(impl._workspaces.values())))
                    _check_metax_panel_workspace(old(), source.hidden, tp)
                    larger, larger_rope = make_inputs(
                        larger_tokens,
                        tp,
                        rank,
                        edge=edge,
                        model_dims=model_dims,
                        **kernel_config,
                    )
                    reference = replace(larger, cache=larger.cache.clone())
                    check_outputs(
                        run_candidate(larger),
                        independent_reference(reference, larger_rope),
                        larger.cache,
                        reference.cache,
                    )
                    (current,) = impl._workspaces.values()
                    assert old() is not None and current is not old()
                    _check_metax_panel_workspace(current, larger.hidden, tp)
                    # Eager must use the larger mapping with the short peer stride.
                    # The captured call below still uses the original mapping.
                    for value in inputs.values():
                        value.cache.fill_(0.375)
                    check({name: functions[name](inputs[name]) for name in names})
                    assert next(iter(impl._workspaces.values())) is current
                    grown = weakref.ref(current)
                    del current

                for replay, scale in enumerate((-0.75, -1.25)):
                    source.hidden.mul_(scale)
                    source.positions.add_(1)
                    source.slots.add_(source.slots >= 0)
                    results = {}
                    for name in names:
                        inputs[name].cache.fill_(0.375)
                        if (
                            check_only
                            and name == "megapreattention"
                            and mode == "cudagraph"
                            and (rank + replay) % 2
                        ):
                            time.sleep(0.02)
                        results[name] = calls[name]()
                        if mode == "cudagraph":
                            results[name] = outputs[name]
                    torch.cuda.synchronize()
                    check(results)
                    del results

                samples = {} if check_only else measure_window(calls, names, iterations)
                if larger_tokens is not None:
                    for graph in graphs.values():
                        graph.reset()
                    graphs.clear()
                    impl.clear_megapreattention_cache()
                    assert old() is None and grown() is None

                    # Without capture, growth releases the old mapping immediately.
                    run_candidate(source)
                    eager = weakref.ref(next(iter(impl._workspaces.values())))
                    run_candidate(larger)
                    assert eager() is None

                ranks = [None] * tp
                record = {
                    "rank": rank,
                    "samples": samples,
                    "native_source": functions["native"].source_evidence,
                }
                dist.all_gather_object(ranks, record)
                if rank == 0:
                    report = {
                        "tp": tp,
                        "tokens": tokens,
                        "mode": mode,
                        "edge": edge,
                        "scope": f"{source.hidden.dtype} MegaPreAttention operator window",
                        "correctness_passed": True,
                        "measurement_jit_free": None if check_only else True,
                        "iterations": iterations,
                        "warmup": warmup,
                        "metrics": (
                            {}
                            if check_only
                            else summarize_samples(ranks, names, iterations)
                        ),
                        "ranks": ranks,
                        "fixture": {
                            "input_origin": "seeded synthetic weights and hidden"
                        },
                    }
                    (Path(directory) / "report.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
        finally:
            try:
                for name in graphs:
                    graphs[name].reset()
                outputs.clear()
                calls.clear()
                graphs.clear()
                if impl is not None:
                    impl.clear_megapreattention_cache()
            finally:
                dist.destroy_process_group()

    METAX_CASES = [
        pytest.param((2048, 16, 2), 2, 1024, False, id="35B-A3B-tp2-text"),
        pytest.param((2048, 16, 2), 2, 1024, True, id="35B-A3B-tp2-strided"),
        pytest.param((5120, 24, 4), 2, 1024, False, id="27B-tp2-text"),
        pytest.param((5120, 24, 4), 2, 1024, True, id="27B-tp2-strided"),
    ]
    if not cfg.QUICK_MODE:
        METAX_CASES += [
            pytest.param((2048, 16, 2), 2, 258, True, id="35B-A3B-tp2-tail"),
            pytest.param((2048, 16, 2), 2, 4096, True, id="35B-A3B-tp2-panels-strided"),
            # Native BF16 rotary products cancel near zero for this seeded input.
            pytest.param((5120, 24, 4), 2, 4096, False, id="27B-tp2-rope-rounding"),
            pytest.param((5120, 24, 4), 2, 8192, False, id="27B-tp2-panels-text"),
            # Seventeen local row tiles leave one tile in the last scheduling group.
            pytest.param(
                (5120, 24, 4), 2, 4352, True, id="27B-tp2-panels-partial-group"
            ),
            pytest.param((2048, 16, 2), 2, 16384, True, id="35B-A3B-tp2-long-panels"),
            # Exercise a partial final scheduling group in the padded receive layout.
            pytest.param(
                (5120, 24, 4), 2, 16640, True, id="27B-tp2-long-partial-group"
            ),
            pytest.param((3072, 20, 4), 2, 4110, True, id="tp2-panels-partial-rows"),
            pytest.param(
                (3136, 12, 1), 2, 1026, True, id="tp2-panels-k64-replicated-kv"
            ),
            pytest.param((2048, 16, 2), 4, 1024, True, id="35B-A3B-tp4-strided"),
            pytest.param((5120, 24, 4), 4, 1024, False, id="27B-tp4-text"),
            pytest.param((5120, 24, 4), 4, 4096, False, id="27B-tp4-panels-text"),
            pytest.param(
                (3136, 12, 1), 4, 4132, True, id="tp4-panels-tail-replicated-kv"
            ),
            # The last receive tile contains one valid row beyond its midpoint.
            pytest.param((6144, 20, 4), 4, 4356, True, id="tp4-panels-midpoint-tail"),
            pytest.param((320, 8, 2), 4, 128, True, id="tp4-single-tile-peer-signals"),
            pytest.param((288, 8, 2), 2, 4098, True, id="tp2-incomplete-receive-chunk"),
            pytest.param((2048, 16, 2), 8, 2048, True, id="35B-A3B-tp8-strided"),
            pytest.param((5120, 24, 4), 8, 32768, False, id="27B-tp8-long"),
        ]

    @pytest.mark.parametrize("model_dims,tp,tokens,edge", METAX_CASES)
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_megapreattention_metax(model_dims, tp, tokens, edge, dtype):
        if flaggems_vllm.vendor_name != "metax" or torch.cuda.device_count() < tp:
            pytest.skip(f"requires {tp} MetaX GPUs")
        result = run_distributed(
            tp,
            tokens,
            "cudagraph",
            warmup=3,
            rounds=1,
            edge=edge,
            check_only=True,
            model_dims=model_dims,
            dtype=dtype,
        )
        assert result["correctness_passed"]
        assert all(len(r["ranks"]) == tp for r in result["reports"])

    @pytest.mark.parametrize(
        "tp,tokens,larger_tokens",
        [
            (2, 4096, 8192),
            # Short peer stride, then a wrapped tail with a single valid row.
            (4, 4132, 16388),
        ],
    )
    def test_megapreattention_metax_workspace_growth(tp, tokens, larger_tokens):
        if flaggems_vllm.vendor_name != "metax" or torch.cuda.device_count() < tp:
            pytest.skip(f"requires {tp} MetaX GPUs")
        run_distributed(
            tp,
            tokens,
            "cudagraph",
            rounds=1,
            warmup=2,
            check_only=True,
            larger_tokens=larger_tokens,
        )

    def check_unaligned_inputs(inputs, rope):
        """Exercise cached TMA inputs and Graph replay with only rank zero offset."""
        for field in ("hidden", "weight"):
            value = getattr(inputs, field)
            offset = int(dist.get_rank(inputs.group) == 0)
            storage = torch.empty(
                value.numel() + offset, device=value.device, dtype=value.dtype
            )
            changed = storage[offset:].view(value.shape)
            changed.copy_(value)
            candidate = replace(
                inputs, **{field: changed}, cache=torch.full_like(inputs.cache, 0.375)
            )
            assert changed.is_contiguous() and changed.data_ptr() % 16 == offset * 2
            # An aligned invocation has already populated the runtime cache.
            run_candidate(candidate)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run_candidate(candidate)
            try:
                for scale in (-0.75, -1.25):
                    changed.mul_(scale)
                    candidate.cache.fill_(0.375)
                    reference_cache = torch.full_like(candidate.cache, 0.375)
                    # Keep the oracle GEMM aligned while exercising candidate staging.
                    reference_weight = candidate.weight
                    if field == "weight" and offset:
                        reference_weight = reference_weight.clone()
                    expected = independent_reference(
                        replace(
                            candidate, weight=reference_weight, cache=reference_cache
                        ),
                        rope,
                    )
                    graph.replay()
                    torch.cuda.synchronize()
                    check_outputs(actual, expected, candidate.cache, reference_cache)
            finally:
                graph.reset()

    @contextmanager
    def worker_context(rank, tp, directory, tokens, mode, device):
        if device.type == "musa":
            os.environ.update(LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE=str(tp))
            torch.musa.set_device(rank)
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state as ps

            # Use Gloo for host barriers and the candidate's peer rendezvous.
            # The native window and reference collectives use the vLLM MCCL group.
            url = f"file://{directory}/rdzv"
            dist.init_process_group(
                "gloo",
                rank=rank,
                world_size=tp,
                init_method=url,
                timeout=timedelta(seconds=240),
            )
            try:
                with set_current_vllm_config(VllmConfig()), torch.inference_mode():
                    ps.init_distributed_environment(tp, rank, url, rank, backend="mccl")
                    ps.initialize_model_parallel(
                        tensor_model_parallel_size=tp, backend="mccl"
                    )
                    try:
                        yield ps.get_tp_group().device_group
                    finally:
                        ps.destroy_model_parallel()
                        ps.destroy_distributed_environment()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()
            return

        from vllm.config import VllmConfig
        from vllm.config.vllm import set_current_vllm_config

        if device.type == "cuda":
            torch.cuda.set_device(rank)
            dist.init_process_group(
                "nccl",
                rank=rank,
                world_size=tp,
                init_method=f"file://{directory}/rdzv",
                device_id=device,
                timeout=timedelta(seconds=180),
            )
            try:
                with set_current_vllm_config(VllmConfig()):
                    yield
            finally:
                dist.destroy_process_group()
            return

        from vllm.config import ParallelConfig
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm.forward_context import set_forward_context
        from vllm_ascend.ascend_config import init_ascend_config
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

        torch.npu.set_device(rank)
        additional_config = {"enable_flashcomm1": True}
        if mode != "cudagraph":
            additional_config["ascend_compilation_config"] = {
                "enable_npugraph_ex": False
            }
        config = VllmConfig(
            parallel_config=ParallelConfig(tensor_parallel_size=tp),
            additional_config=additional_config,
        )
        try:
            with set_current_vllm_config(config):
                init_ascend_config(config)
                init_device_properties_triton()
                init_distributed_environment(
                    world_size=tp,
                    rank=rank,
                    local_rank=rank,
                    distributed_init_method=f"file://{directory}/rdzv",
                    backend="hccl",
                    timeout=timedelta(seconds=180),
                )
                initialize_model_parallel(tensor_model_parallel_size=tp, backend="hccl")
                with set_forward_context(None, config, num_tokens=tokens):
                    _EXTRA_CTX.flash_comm_v1_enabled = True
                    _EXTRA_CTX.pad_size = 0
                    with torch.npu.stream(torch.npu.Stream()):
                        yield
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()

    def _worker(
        rank,
        tp,
        tokens,
        mode,
        iterations,
        warmup,
        edge,
        check_only,
        directory,
        model_dims,
        kernel_config,
    ):
        device_type = {"ascend": "npu", "mthreads": "musa"}.get(
            flaggems_vllm.vendor_name, "cuda"
        )

        device = torch.device(device_type, rank)
        with worker_context(rank, tp, directory, tokens, mode, device) as native_group:
            _run_worker(
                rank,
                tp,
                tokens,
                mode,
                iterations,
                warmup,
                edge,
                check_only,
                directory,
                model_dims,
                kernel_config,
                device,
                native_group,
            )

    def _run_worker(
        rank,
        tp,
        tokens,
        mode,
        iterations,
        warmup,
        edge,
        check_only,
        directory,
        model_dims,
        kernel_config,
        device,
        native_group,
    ):
        ascend = device.type == "npu"
        musa = device.type == "musa"
        device_api = getattr(torch, device.type)
        workspace_capacity = kernel_config.pop("workspace_capacity", None)
        source, rope = make_inputs(
            tokens,
            tp,
            rank,
            edge=edge,
            model_dims=model_dims,
            device=device,
            **kernel_config,
        )
        if device.type == "cuda":
            from flaggems_vllm.runtime.backend._nvidia.hopper.ops import (
                megapreattention as impl,
            )

        names = ["megapreattention"] if check_only else ["native", "megapreattention"]
        inputs = {
            name: replace(source, cache=torch.full_like(source.cache, 0.375))
            for name in names
        }
        ascend_windows = {}
        candidate = run_candidate
        if ascend:
            candidate = AscendCandidateWindow(
                inputs["megapreattention"], capacity=workspace_capacity
            )
            ascend_windows["megapreattention"] = candidate
            runtime = candidate.runtime
            if workspace_capacity is not None:
                rows = (
                    min(workspace_capacity, 2 * runtime.cores * runtime.block_rows) * tp
                )
                assert runtime.gathered.numel() == rows * source.hidden.shape[1]
                assert candidate.workspace.projected.shape[0] == rows
                assert candidate.workspace.prepared.shape[0] == rows

        def logical_cache(name):
            return (
                ascend_windows[name].logical_cache() if ascend else inputs[name].cache
            )

        def clear_cache(name):
            cache = ascend_windows[name].cache if ascend else inputs[name].cache
            cache.fill_(0.375)

        def candidate_with_other_current_device(value):
            other = (rank + 1) % tp
            with device_api.device(other):
                result = candidate(value)
                assert device_api.current_device() == other
            assert all(
                tensor.device == value.hidden.device for tensor in result.tensors()
            )
            assert all(
                w.communication.device == value.hidden.device
                for w in impl._windows.values()
            )
            return result

        functions = {
            "megapreattention": (
                candidate_with_other_current_device
                if check_only and device.type == "cuda"
                else candidate
            ),
        }
        if not check_only:
            from benchmark.test_megapreattention import (
                AscendNativeWindow,
                MusaNativeWindow,
                NativeWindow,
                measure_window,
                summarize_samples,
            )

            if ascend:
                native = AscendNativeWindow(inputs["native"])
                ascend_windows["native"] = native
            elif musa:
                inputs["native"].group = native_group
                native = MusaNativeWindow(inputs["native"])
            else:
                native = NativeWindow(inputs["native"], rope, edge=edge)
            functions["native"] = native
        # Original-input oracle is independent of both native and candidate scratch.
        oracle_cache = torch.full_like(source.cache, 0.375)
        reference = replace(source, cache=oracle_cache)
        if musa:
            reference.group = native_group

        def validate(name, actual, oracle):
            if musa and name == "native":
                native.check(inputs[name], actual, oracle)
            else:
                check_outputs(actual, oracle, logical_cache(name), oracle_cache)

        oracle = independent_reference(reference, rope)
        for name in names:
            actual = functions[name](inputs[name])
            device_api.synchronize()
            validate(name, actual, oracle)
        for _ in range(warmup):
            for name in names:
                functions[name](inputs[name])
                if ascend:
                    device_api.synchronize()
        device_api.synchronize()
        graphs, outputs = {}, {}
        if mode == "cudagraph":
            for name in names:
                dist.barrier()
                if musa:
                    if name == "megapreattention":
                        graphs[name], outputs[name] = capture_musa_candidate(
                            inputs[name]
                        )
                    else:
                        graphs[name] = device_api.MUSAGraph()
                        with device_api.graph(graphs[name]):
                            outputs[name] = functions[name](inputs[name])
                    continue
                graph = device_api.NPUGraph() if ascend else device_api.CUDAGraph()
                with device_api.graph(
                    graph,
                    stream=device_api.current_stream() if ascend else None,
                    capture_error_mode="global",
                ):
                    outputs[name] = functions[name](inputs[name])
                graphs[name] = graph

        calls = {
            name: (
                graphs[name].replay
                if mode == "cudagraph"
                else lambda name=name: functions[name](inputs[name])
            )
            for name in names
        }
        # Changed input and poisoned payload must work with the same registered runtime/Graph.
        for scale in (-0.75, -1.25):
            source.hidden.mul_(scale)
            oracle_cache.fill_(0.375)
            if musa:
                source.positions.add_(1)
                source.slots[1::7].fill_(-1)
            oracle = independent_reference(reference, rope)
            if ascend:
                candidate.runtime.gathered.fill_(float("nan"))
                # Poison every destination before peers can start writing.
                device_api.synchronize()
                dist.barrier()
            elif not musa:
                for window in impl._windows.values():
                    window.communication.buffer.fill_(float("nan"))
            for name in names:
                clear_cache(name)
                if mode == "cudagraph":
                    graphs[name].replay()
                    actual = outputs[name]
                else:
                    actual = functions[name](inputs[name])
                device_api.synchronize()
                validate(name, actual, oracle)
        # Unsupported metadata is rejected before any collective initialization.
        unsupported = {}
        check_contract = (
            check_only
            and not musa
            and tp == 2
            and tokens == 1024
            and model_dims == (2048, 16, 2)
            and kernel_config["eps"] == 1e-6
        )
        if check_contract and not ascend:
            check_unaligned_inputs(inputs["megapreattention"], rope)
        if check_contract:
            name = "megapreattention"
            value = inputs[name]
            bad_cases = {
                "fp32": replace(value, hidden=value.hidden.float()),
                "strided_hidden": replace(
                    value,
                    hidden=torch.empty(
                        (tokens // tp, value.hidden.shape[1] * 2),
                        device=device,
                        dtype=torch.bfloat16,
                    )[:, ::2],
                ),
                "requires_grad": replace(
                    value, weight=value.weight.clone().requires_grad_(True)
                ),
                "wrong_heads": replace(
                    value,
                    config=replace(
                        value.config, num_q_heads=value.config.num_q_heads + 1
                    ),
                ),
                "empty": replace(
                    value,
                    hidden=value.hidden[:0],
                    positions=value.positions[:, :0],
                    slots=value.slots[:0],
                ),
            }
            unsupported[name] = {}
            input_errors = (
                (AssertionError, NotImplementedError) if ascend else AssertionError
            )
            for label, bad in bad_cases.items():
                try:
                    candidate(bad)
                except input_errors:
                    unsupported[name][label] = True
                else:
                    raise AssertionError(
                        f"{name} silently accepted unsupported {label}"
                    )
            del bad_cases

        if ascend and graphs:
            # Exercise reuse across ranks with no host barrier between replays.
            for _ in range(4):
                source.hidden.mul_(0.875)
                for name in names:
                    calls[name]()
            oracle_cache.fill_(0.375)
            oracle = independent_reference(replace(source, cache=oracle_cache), rope)
            device_api.synchronize()
            for name in names:
                check_outputs(outputs[name], oracle, logical_cache(name), oracle_cache)

        samples = {name: {"wall": [], "device": []} for name in names}
        if not check_only:
            samples = measure_window(calls, names, iterations, device_api=device_api)
        record = {
            "rank": rank,
            "samples": samples,
            "unsupported": unsupported,
            "jit_free": None if check_only else True,
            "native_source": None if check_only else native.source_evidence,
        }
        ranks = [None] * tp
        dist.all_gather_object(ranks, record)
        dist.barrier()
        device_api.synchronize()
        for graph in graphs.values():
            graph.reset()
        outputs.clear()
        graphs.clear()
        calls.clear()
        if ascend:
            candidate.workspace.close()
            candidate.runtime.close()
        elif musa:
            from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
                release_workspace,
            )

            release_workspace(inputs["megapreattention"].group, device)
        else:
            with device_api.device((rank + 1) % tp):
                impl.clear_megapreattention_cache()
                assert device_api.current_device() == (rank + 1) % tp
        if rank == 0:
            metrics = {} if check_only else summarize_samples(ranks, names, iterations)
            report = {
                "tp": tp,
                "backend": device.type,
                "tokens": tokens,
                "mode": mode,
                "edge": edge,
                "scope": "BF16 megapreattention window, not complete model inference",
                "correctness_passed": True,
                "measurement_jit_free": None if check_only else True,
                "iterations": iterations,
                "warmup": warmup,
                "metrics": metrics,
                "ranks": ranks,
                "fixture": {"input_origin": "seeded synthetic weights and hidden"},
            }
            (Path(directory) / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )

    def _check_split_rope_output(actual, expected, config):
        actual = actual.reshape(-1, config.head_dim)
        expected = expected.reshape(-1, config.head_dim)
        rotary_dim = config.rotary_dim
        gems_assert_close(
            actual[:, rotary_dim:],
            expected[:, rotary_dim:],
            torch.bfloat16,
            atol=BF16_ATOL,
        )
        actual = actual[:, :rotary_dim].reshape(-1, 2, rotary_dim // 2).float()
        expected = expected[:, :rotary_dim].reshape_as(actual).float()
        # Near cancellation, a BF16 rounding step in the input can dominate
        # one rotated component. Bound that error by the scale of its pair.
        pair_scale = expected.abs().amax(dim=1, keepdim=True)
        tolerance = torch.maximum(
            BF16_ATOL + 0.016 * expected.abs(), 2**-7 * pair_scale
        )
        error = (actual - expected).abs() / tolerance
        torch.testing.assert_close(error, error.clamp_max(1), rtol=0, atol=0)

    def _check_ppu_outputs(actual, expected, inputs, ref_cache, *, split_rope=None):
        if split_rope is not None:
            (projection,) = actual.workspace
            (reference_projection,) = expected.workspace
            torch.testing.assert_close(
                projection, reference_projection, rtol=2**-7, atol=2e-5
            )
            # Normalization can amplify small differences between the two GEMMs.
            # Check the split epilogue against the native reference on its own projection.
            split_inputs = replace(inputs, cache=torch.full_like(ref_cache, 0.375))
            expected = _reference_postprocess(split_inputs, split_rope, projection)
            ref_cache = split_inputs.cache
            _check_split_rope_output(actual.query, expected.query, inputs.config)
            _check_split_rope_output(actual.key, expected.key, inputs.config)
        else:
            check_outputs(actual, expected, inputs.cache, ref_cache)

        torch.testing.assert_close(actual.value, expected.value, rtol=0, atol=0)
        torch.testing.assert_close(actual.gate, expected.gate, rtol=0, atol=0)
        block_size = inputs.cache.shape[2]
        written = torch.zeros(
            (inputs.cache.shape[0], block_size),
            device=inputs.cache.device,
            dtype=torch.bool,
        )
        valid = inputs.slots >= 0
        slots = inputs.slots[valid]
        blocks, offsets = slots // block_size, slots % block_size
        head_dim = inputs.config.head_dim
        cached = inputs.cache[blocks, :, offsets]
        tokens = inputs.positions.shape[1]
        torch.testing.assert_close(
            (cached[..., :head_dim], cached[..., head_dim:]),
            (
                actual.key.reshape(tokens, -1, head_dim)[valid],
                actual.value.reshape(tokens, -1, head_dim)[valid],
            ),
            rtol=0,
            atol=0,
        )
        written[blocks, offsets] = True
        untouched = inputs.cache.transpose(1, 2)[~written]
        torch.testing.assert_close(
            untouched, torch.full_like(untouched, 0.375), rtol=0, atol=0
        )

        return {
            name: (a.float() - b.float()).abs().max().item()
            for name, a, b in zip(
                ("query", "key", "value", "gate", "kv_cache"),
                (*actual.tensors(), inputs.cache),
                (*expected.tensors(), ref_cache),
            )
        }

    def _ppu_worker(
        rank,
        tp,
        tokens,
        mode,
        iterations,
        warmup,
        edge,
        check_only,
        directory,
        model_dims,
        kernel_config,
    ):
        from vllm.config import VllmConfig
        from vllm.config.vllm import set_current_vllm_config

        from flaggems_vllm.runtime.backend._thead.ops.megapreattention import (
            clear_megapreattention_cache,
        )

        larger_tokens = kernel_config.get("larger_tokens")
        input_options = {
            name: value
            for name, value in kernel_config.items()
            if name != "larger_tokens"
        }
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl",
            init_method=f"file://{directory}/rdzv",
            rank=rank,
            world_size=tp,
            device_id=device,
            timeout=timedelta(seconds=90),
        )
        # PCCL 2.1 on this PPU can fault in the reference AllGather at TP3.
        reference_group = dist.new_group(backend="gloo") if tp & (tp - 1) else None
        graphs = {}
        native_context = set_current_vllm_config(VllmConfig())
        native_context.__enter__()
        try:
            inputs, rope = make_inputs(
                tokens, tp, rank, model_dims=model_dims, edge=edge, **input_options
            )
            if check_only:
                with pytest.raises(NotImplementedError, match="requires BF16"):
                    run_candidate(replace(inputs, hidden=inputs.hidden.float()))
                with pytest.raises(NotImplementedError, match="requires D256 and R64"):
                    run_candidate(inputs, rotary_dim=32)
                with pytest.raises(ValueError, match="invalid packed"):
                    run_candidate(replace(inputs, weight=inputs.weight[:-1]))
                with pytest.raises(ValueError, match="invalid MRoPE"):
                    run_candidate(inputs, mrope_section=(0, 0, 0))

                with pytest.raises(ValueError, match="invalid MRoPE mode"):
                    run_candidate(inputs, mrope_mode="unknown")
                with pytest.raises(ValueError, match="missing time section"):
                    run_candidate(
                        inputs, mrope_section=(0, 16, 16), mrope_mode="interleaved"
                    )

            reference = replace(inputs, cache=torch.full_like(inputs.cache, 0.375))
            expected = independent_reference(reference, rope, reference_group)
            calls = {"megapreattention": (run_candidate, inputs)}
            if not check_only:
                from benchmark.test_megapreattention import (
                    SplitWindow,
                    measure_window,
                    summarize_samples,
                )

                calls["native"] = (
                    SplitWindow(inputs, rope),
                    replace(inputs, cache=torch.full_like(inputs.cache, 0.375)),
                )
            if larger_tokens is not None:
                larger, larger_rope = make_inputs(
                    larger_tokens,
                    tp,
                    rank,
                    model_dims=model_dims,
                    edge=edge,
                    **input_options,
                )
                larger_reference = replace(
                    larger, cache=torch.full_like(larger.cache, 0.375)
                )
                larger_expected = independent_reference(
                    larger_reference, larger_rope, reference_group
                )
                # Initialize the larger workspace before capture.
                run_candidate(larger)
                torch.cuda.synchronize()
            errors, outputs = {}, {}
            for name, (call, args) in calls.items():
                errors[name] = _check_ppu_outputs(
                    call(args),
                    expected,
                    args,
                    reference.cache,
                    split_rope=rope if name == "native" else None,
                )
                for _ in range(warmup):
                    call(args)
                torch.cuda.synchronize()
                if reference_group is None:
                    dist.barrier(device_ids=[rank])
                else:
                    dist.barrier(group=reference_group)
                graph = graphs[name] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outputs[name] = call(args)
            if larger_tokens is not None:
                larger_actual = run_candidate(larger)
                _check_ppu_outputs(
                    larger_actual, larger_expected, larger, larger_reference.cache
                )
            inputs.hidden.mul_(-0.75)
            reference.cache.fill_(0.375)
            expected = independent_reference(reference, rope, reference_group)
            for name, (_, args) in calls.items():
                args.cache.fill_(0.375)
                graphs[name].replay()
                torch.cuda.synchronize()
                for tensor, error in _check_ppu_outputs(
                    outputs[name],
                    expected,
                    args,
                    reference.cache,
                    split_rope=rope if name == "native" else None,
                ).items():
                    errors[name][tensor] = max(errors[name][tensor], error)

            if check_only:
                # Replay without a rank barrier between launches. Each launch must
                # protect the peer's remaining readers of the previous payload.
                changed = inputs.hidden.clone()
                for _ in range(4):
                    changed.mul_(-0.5)
                reference.cache.fill_(0.375)
                expected = independent_reference(
                    replace(reference, hidden=changed), rope, reference_group
                )
                inputs.cache.fill_(0.375)
                for _ in range(4):
                    inputs.hidden.mul_(-0.5)
                    graphs["megapreattention"].replay()
                torch.cuda.synchronize()
                for tensor, error in _check_ppu_outputs(
                    outputs["megapreattention"], expected, inputs, reference.cache
                ).items():
                    errors["megapreattention"][tensor] = max(
                        errors["megapreattention"][tensor], error
                    )

            rank_path = Path(directory) / f"rank{rank}.json"
            if check_only:
                rank_path.write_text(
                    json.dumps({"rank": rank, "max_abs_error": errors})
                )
            else:
                names = list(calls)
                timings = measure_window(
                    {name: graphs[name].replay for name in names}, names, iterations
                )
                rank_path.write_text(
                    json.dumps(
                        {"rank": rank, "max_abs_error": errors, "samples": timings}
                    )
                )
            if reference_group is None:
                dist.barrier(device_ids=[rank])
            else:
                dist.barrier(group=reference_group)
            if rank == 0:
                ranks = [
                    json.loads((Path(directory) / f"rank{i}.json").read_text())
                    for i in range(tp)
                ]
                report = {"ranks": ranks}
                if not check_only:
                    report["metrics"] = summarize_samples(ranks, names, iterations)
                (Path(directory) / "report.json").write_text(json.dumps(report))
        finally:
            for graph in graphs.values():
                graph.reset()
            torch.cuda.synchronize()
            clear_megapreattention_cache()
            dist.destroy_process_group()
            native_context.__exit__(None, None, None)

    def _join_workers(context):
        deadline = time.monotonic() + 600
        try:
            while not context.join(timeout=1):
                if time.monotonic() >= deadline:
                    raise TimeoutError("megapreattention worker round exceeded 600s")
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
            for process in context.processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)

    def run_distributed(
        tp,
        tokens,
        mode,
        *,
        iterations=100,
        warmup=20,
        rounds=5,
        edge=False,
        check_only=False,
        model_dims=(2048, 16, 2),
        head_dim=256,
        rotary_dim=64,
        mrope_section=(11, 11, 10),
        eps=1e-6,
        mrope_mode="qwen",
        fixture_path=None,
        multimodal=False,
        larger_tokens=None,
        baseline_only=False,
        dtype=torch.bfloat16,
        workspace_capacity=None,
    ):
        """Run independent rounds with a shared input and reference implementation."""
        import torch.multiprocessing as mp

        model_dims = tuple(model_dims)
        kernel_config = dict(
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            mrope_section=tuple(mrope_section),
            eps=eps,
        )
        worker = _worker
        if flaggems_vllm.vendor_name == "mthreads":
            require_musa(tp)
        if flaggems_vllm.vendor_name == "ascend":
            require_ascend(tp)
            kernel_config.update(workspace_capacity=workspace_capacity)
        if flaggems_vllm.vendor_name == "thead":
            if mode != "cudagraph":
                raise ValueError(
                    "PPU MegaPreAttention measurement requires cudagraph mode"
                )
            worker = _ppu_worker
            kernel_config.update(
                mrope_mode=mrope_mode,
                fixture_path=fixture_path,
                multimodal=multimodal,
                larger_tokens=larger_tokens,
            )
        elif flaggems_vllm.vendor_name == "metax":
            if larger_tokens is not None and (mode != "cudagraph" or baseline_only):
                raise ValueError("workspace growth requires a candidate Graph")
            worker = partial(
                _metax_worker, baseline_only=baseline_only, larger_tokens=larger_tokens
            )
            kernel_config["dtype"] = dtype
        elif baseline_only:
            raise ValueError("baseline-only execution is supported on MetaX")
        reports = []
        for _ in range(rounds):
            with tempfile.TemporaryDirectory(prefix="megapreattention-") as directory:
                context = mp.spawn(
                    worker,
                    args=(
                        tp,
                        tokens,
                        mode,
                        iterations,
                        warmup,
                        edge,
                        check_only,
                        directory,
                        model_dims,
                        kernel_config,
                    ),
                    nprocs=tp,
                    join=False,
                )
                _join_workers(context)
                reports.append(
                    json.loads((Path(directory) / "report.json").read_text())
                )
        summary = {}
        if not check_only:
            from benchmark.test_megapreattention import summarize_rounds

            summary = summarize_rounds(reports, mode)
        result = {
            "model_dims": model_dims,
            "kernel_config": {
                k: str(v) if isinstance(v, torch.dtype) else v
                for k, v in kernel_config.items()
            },
            "tp": tp,
            "tokens": tokens,
            "mode": mode,
            "correctness_passed": True,
            "measurement_jit_free": None if check_only else True,
            "fixture": fixture_path or "seeded synthetic",
            "summary": summary,
            "reports": reports,
        }
        return result

    def require_musa(tp):
        if flaggems_vllm.vendor_name != "mthreads":
            pytest.skip("requires Moore Threads accelerators")
        pytest.importorskip("torch_musa")
        if torch.musa.device_count() < tp or any(
            torch.musa.get_device_capability(rank) != (3, 1) for rank in range(tp)
        ):
            pytest.skip(f"requires {tp} MP31 devices")

    def require_ascend(tp):
        if (
            flaggems_vllm.vendor_name != "ascend"
            or tp not in (2, 4)
            or torch.npu.device_count() < tp
        ):
            pytest.skip(f"requires {tp} Ascend NPUs and TP2/4")

    def require_hopper(tp=1):
        if not torch.cuda.is_available() or torch.cuda.device_count() < tp:
            pytest.skip(f"requires {tp} CUDA GPUs")
        if any(torch.cuda.get_device_capability(i) != (9, 0) for i in range(tp)):
            pytest.skip("requires SM90 GPUs")

    # The shared worker checks changed-input Graph replay and poisoned transport.
    # Cover each scheduling path without a second private-input test suite.
    CASES = [
        ((2048, 16, 2), 2, 1024, "cudagraph", True),
        ((5120, 24, 4), 2, 1024, "cudagraph", False),
        ((3072, 32, 8), 2, 1024, "cudagraph", True),
    ]
    if not cfg.QUICK_MODE:
        CASES += [
            ((2048, 16, 2), 2, 1280, "cudagraph", True),
            ((2048, 16, 2), 2, 32768, "cudagraph", True),
            ((2048, 16, 2), 4, 1536, "operator", True),
            ((2048, 16, 2), 4, 32768, "cudagraph", True),
            ((2048, 16, 2), 8, 2048, "cudagraph", True),
            ((2048, 16, 2), 8, 32768, "operator", False),
            ((5120, 24, 4), 4, 1024, "operator", True),
            ((5120, 24, 4), 8, 32768, "cudagraph", True),
            ((1024, 32, 16), 4, 1024, "cudagraph", True),
        ]

    @pytest.mark.parametrize("model_dims,tp,tokens,mode,edge", CASES)
    def test_megapreattention(model_dims, tp, tokens, mode, edge):
        if flaggems_vllm.vendor_name != "ascend":
            require_hopper(tp)
        result = run_distributed(
            tp,
            tokens,
            mode,
            warmup=3,
            rounds=1,
            edge=edge,
            check_only=True,
            model_dims=model_dims,
        )
        assert result["correctness_passed"]
        assert all(len(r["ranks"]) == tp for r in result["reports"])

    def test_megapreattention_metadata_bounds():
        require_hopper()

        from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megapreattention import (
            _initialize_metadata,
        )

        words, programs = 2050, 132
        flags = torch.full((words + 8,), 17, device="cuda", dtype=torch.uint64)
        counters = torch.full((programs + 8,), 17, device="cuda", dtype=torch.int64)
        _initialize_metadata[(triton.cdiv(words, 1024),)](
            flags[:words], counters[:programs], words, COUNTERS=programs, num_warps=4
        )
        torch.cuda.synchronize()
        assert flags.cpu().tolist() == [0] * words + [17] * 8
        assert counters.cpu().tolist() == [0] * programs + [17] * 8

    @triton.jit
    def _probe_packed_input_offsets(
        tiles, vectors, out, TILE_WORDS: tl.constexpr, offset_fn: tl.constexpr
    ):
        i = tl.arange(0, 4)
        offsets = offset_fn(tl.load(tiles + i), tl.load(vectors + i), TILE_WORDS)
        tl.store(out + i, offsets)

    def test_megapreattention_packed_input_offset_bounds():
        require_hopper()
        from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megapreattention import (
            _packed_input_word_offset,
        )

        tile_words = 128 * 5120 // 2
        boundary = 2**31
        tile, remainder = divmod(boundary, tile_words)
        tiles = [tile, tile, tile + 1, 8191]
        vectors = [remainder // 4 - 1, remainder // 4, 0, tile_words // 4 - 1]
        actual = torch.empty(4, dtype=torch.int64, device="cuda")
        _probe_packed_input_offsets[(1,)](
            torch.tensor(tiles, dtype=torch.int32, device="cuda"),
            torch.tensor(vectors, dtype=torch.int32, device="cuda"),
            actual,
            TILE_WORDS=tile_words,
            offset_fn=_packed_input_word_offset,
            num_warps=1,
        )
        assert actual.tolist() == [
            boundary - 4,
            boundary,
            (tile + 1) * tile_words,
            1048576 * 5120 // 2 - 4,
        ]

    ROPE_CASES = [
        (2, (16, 8, 8), 1e-5),
        (4, (8, 12, 12), 1e-4),
    ]

    @pytest.mark.parametrize("tp,sections,eps", ROPE_CASES)
    def test_megapreattention_rope_parameters(tp, sections, eps):
        if flaggems_vllm.vendor_name != "ascend":
            require_hopper(tp)
        result = run_distributed(
            tp,
            1024,
            "cudagraph",
            warmup=3,
            rounds=1,
            edge=True,
            check_only=True,
            mrope_section=sections,
            eps=eps,
        )
        assert result["correctness_passed"]

    def require_ppu(tp):
        if flaggems_vllm.vendor_name != "thead" or torch.cuda.device_count() < tp:
            pytest.skip(f"requires {tp} T-Head PPUs")

    @pytest.mark.megapreattention
    @pytest.mark.parametrize("mode", ["qwen", "interleaved"])
    @pytest.mark.parametrize("sections", [(11, 11, 10), (8, 12, 12), (16, 8, 8)])
    def test_megapreattention_ppu_rope_modes(mode, sections):
        require_ppu(2)
        run_distributed(
            2,
            258,
            "cudagraph",
            rounds=1,
            warmup=2,
            check_only=True,
            model_dims=(320, 8, 2),
            mrope_mode=mode,
            mrope_section=sections,
            multimodal=True,
        )

    @pytest.mark.parametrize(
        "tp,tokens,model_dims,edge,sections",
        [
            (2, 1024, (2048, 16, 2), False, (11, 11, 10)),
            (2, 768, (2048, 16, 4), True, (8, 12, 12)),
            (2, 256, (256, 4, 1), True, (16, 8, 8)),
            (3, 384, (256, 6, 3), False, (11, 11, 10)),
            (4, 2048, (256, 8, 4), True, (8, 12, 12)),
            (8, 4096, (256, 16, 2), True, (16, 8, 8)),
            (16, 2048, (256, 16, 2), True, (16, 8, 8)),
            (1, 1, (256, 4, 2), True, (11, 11, 10)),
            (2, 34, (320, 8, 2), True, (16, 8, 8)),
            (2, 128, (256, 4, 1), False, (11, 11, 10)),
            (3, 387, (256, 6, 3), False, (16, 8, 8)),
            (4, 1036, (320, 8, 4), True, (8, 12, 12)),
            (8, 520, (256, 16, 2), True, (16, 8, 8)),
        ],
    )
    def test_megapreattention_ppu(tp, tokens, model_dims, edge, sections):
        require_ppu(tp)
        from flaggems_vllm.runtime.backend._thead.ops import megapreattention

        assert flaggems_vllm.megapreattention is megapreattention
        assert flaggems_vllm.ops.__all__.count("megapreattention") == 1
        run_distributed(
            tp,
            tokens,
            "cudagraph",
            rounds=1,
            warmup=2,
            check_only=True,
            model_dims=model_dims,
            edge=edge,
            mrope_section=sections,
        )

    @pytest.mark.parametrize("tokens", [34, 256])
    def test_megapreattention_replay_after_larger_shape(tokens):
        require_ppu(2)
        run_distributed(
            2,
            tokens,
            "cudagraph",
            rounds=1,
            warmup=2,
            check_only=True,
            larger_tokens=8192,
        )

    def test_megapreattention_large_cache_offsets():
        require_ppu(1)
        from flaggems_vllm.runtime.backend._thead.ops.megapreattention_kernel import (
            _cache_offset,
        )

        @triton.jit
        def probe(output, slot):
            head = tl.program_id(0)
            offset = _cache_offset(slot, head, 1 << 32, 1 << 30, 512, 1 << 21)
            tl.store(output + head, offset)

        output = torch.empty(4, dtype=torch.int64, device="cuda")
        probe[(4,)](output, (1 << 21) + 7)
        assert output.tolist() == [
            (1 << 32) + (head << 30) + 7 * 512 for head in range(4)
        ]

    @pytest.mark.parametrize("tp,tokens", ((2, 518), (4, 10780), (2, 16390)))
    def test_megapreattention_ascend_tail(tp, tokens):
        require_ascend(tp)
        result = run_distributed(
            tp, tokens, "cudagraph", warmup=3, rounds=1, edge=True, check_only=True
        )
        assert result["correctness_passed"]

    def test_megapreattention_ascend_workspace_capacity():
        tp = 2
        require_ascend(tp)
        result = run_distributed(
            tp,
            518,
            "cudagraph",
            rounds=1,
            warmup=3,
            edge=True,
            check_only=True,
            workspace_capacity=32768,
            model_dims=(2080, 14, 2),
            head_dim=128,
            rotary_dim=32,
            mrope_section=(6, 5, 5),
            eps=0,
        )
        assert result["correctness_passed"]

    def _ascend_subgroup_worker(rank, directory):
        device = torch.device("npu", rank)
        with worker_context(rank, 4, directory, 518, "cudagraph", device):
            groups = [
                dist.new_group(ranks=pair, backend="hccl") for pair in ([0, 2], [1, 3])
            ]
            group = groups[rank % 2]
            inputs, rope = make_inputs(518, 2, group.rank(), device=device, edge=True)
            inputs.group = group
            inputs.hidden.mul_(rank + 1)
            first = AscendCandidateWindow(inputs)
            second = AscendCandidateWindow(inputs, runtime=first.runtime)
            with pytest.raises(RuntimeError, match="workspaces"):
                first.runtime.close()
            with torch.npu.stream(torch.npu.Stream()), pytest.raises(
                RuntimeError, match="stream"
            ):
                first(inputs)
            first(inputs)
            second(inputs)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=first.runtime.stream):
                outputs = first(inputs), second(inputs)
            try:
                inputs.hidden.neg_()
                expected = independent_reference(inputs, rope)
                graph.replay()
                torch.npu.synchronize()
                for layer, output in zip((first, second), outputs):
                    check_outputs(output, expected, layer.logical_cache(), inputs.cache)
            finally:
                graph.reset()
            first.workspace.close()
            with pytest.raises(RuntimeError, match="closed"):
                first(inputs)
            check_outputs(
                second(inputs), expected, second.logical_cache(), inputs.cache
            )
            second.workspace.close()
            first.runtime.close()
            dist.destroy_process_group(group)

    def test_megapreattention_ascend_tp_subgroups():
        require_ascend(4)
        with tempfile.TemporaryDirectory(prefix="megapreattention-tp-") as directory:
            context = torch.multiprocessing.spawn(
                _ascend_subgroup_worker, args=(directory,), nprocs=4, join=False
            )
            _join_workers(context)

    def musa_capture_node_types(device):
        """Read the graph being captured on this stream using the MUSA runtime."""
        rt = ctypes.CDLL("libmusart.so")
        get_capture = rt.musaStreamGetCaptureInfo_v2
        get_capture.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        get_nodes = rt.musaGraphGetNodes
        get_nodes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        get_type = rt.musaGraphNodeGetType
        get_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]

        def check(code, operation):
            assert code == 0, f"{operation} failed with MUSA error {code}"

        stream = torch.musa.current_stream(device).musa_stream
        active, graph = ctypes.c_int(), ctypes.c_void_p()
        check(
            get_capture(
                stream, ctypes.byref(active), None, ctypes.byref(graph), None, None
            ),
            "get active capture graph",
        )
        assert active.value == 1 and graph.value
        count = ctypes.c_size_t()
        check(get_nodes(graph, None, ctypes.byref(count)), "count graph nodes")
        if not count.value:
            return []
        nodes = (ctypes.c_void_p * count.value)()
        check(get_nodes(graph, nodes, ctypes.byref(count)), "get graph nodes")
        types = []
        for node in nodes:
            kind = ctypes.c_int()
            check(get_type(node, ctypes.byref(kind)), "get graph node type")
            types.append(kind.value)
        return types

    def capture_musa_candidate(inputs, **kwargs):
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            before = musa_capture_node_types(inputs.hidden.device)
            output = run_candidate(inputs, **kwargs)
            after = musa_capture_node_types(inputs.hidden.device)
        assert before == [] and after == [0], (before, after)  # musaGraphNodeTypeKernel
        return graph, output

    def _musa_graph_worker(rank, tp, rendezvous, tokens, model_dims, backend, edge):
        import torch_musa  # noqa: F401

        from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
            release_workspace,
        )

        torch.musa.set_device(rank)
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=tp,
            timeout=timedelta(seconds=120),
        )
        try:
            inputs, rope = make_inputs(
                tokens,
                tp,
                rank,
                device=f"musa:{rank}",
                edge=edge,
                model_dims=model_dims,
                mrope_section=(14, 8, 10) if edge else (11, 11, 10),
                eps=3e-6 if edge else 1e-6,
            )
            if backend == "mccl":
                inputs.group = dist.new_group(backend="mccl")
            # Keep some ranks aligned while offsetting hidden and weight pointers.
            if edge:
                offsets = {"hidden": 0, "weight": 0 if tp == 2 else 1}
                for field, rank_to_offset in offsets.items():
                    value = getattr(inputs, field)
                    if rank == rank_to_offset:
                        storage = value.new_empty(value.numel() + 1)
                        shifted = storage[1:].view_as(value)
                        shifted.copy_(value)
                        assert shifted.is_contiguous() and shifted.data_ptr() % 16 == 2
                        setattr(inputs, field, shifted)
                    else:
                        assert value.data_ptr() % 16 == 0
            for _ in range(3):
                run_candidate(inputs)
            torch.musa.synchronize()
            dist.barrier()
            if not edge:
                # Rebind the warmed signature to new storage before capture.
                # On one rank, also alternate paired and single-head launches
                # on the same queues without changing the group geometry.
                if rank == 0:
                    storage = inputs.hidden.new_empty(inputs.hidden.numel() + 1)
                    shifted = storage[1:].view_as(inputs.hidden)
                    shifted.copy_(inputs.hidden)
                    run_candidate(replace(inputs, hidden=shifted))
                else:
                    run_candidate(inputs)
                # Include a BF16 rounding boundary in the 16K TP4 Q rotation.
                inputs.hidden = inputs.hidden.clone().mul_(-0.875)
                inputs.weight = inputs.weight.clone().mul_(-0.625)
                inputs.positions.add_(1)
                torch.musa.synchronize()
                dist.barrier()
            graph, actual = capture_musa_candidate(inputs)
            for index, scale in enumerate((1.0, -0.75, -1.25)):
                if index:
                    inputs.hidden.mul_(scale)
                    inputs.weight.mul_(scale)
                    inputs.positions.add_(1)
                    inputs.slots[1::7].fill_(-1)
                inputs.cache.fill_(0.375)
                reference_cache = torch.full_like(inputs.cache, 0.375)
                expected = independent_reference(
                    replace(
                        inputs, weight=inputs.weight.clone(), cache=reference_cache
                    ),
                    rope,
                    reference_group=dist.group.WORLD,
                )
                dist.barrier()
                graph.replay()
                torch.musa.synchronize()
                check_outputs(actual, expected, inputs.cache, reference_cache)
            graph.reset()
            release_workspace(inputs.group, inputs.hidden.device)
        finally:
            dist.destroy_process_group()

    def _musa_workspace_worker(rank, tp, rendezvous):
        import torch_musa  # noqa: F401

        from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
            MegaPreAttentionWorkspace,
        )

        torch.musa.set_device(rank)
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=tp,
            timeout=timedelta(seconds=120),
        )
        group = dist.group.WORLD
        try:
            small, large, oversized = [
                make_inputs(n, tp, rank, device=f"musa:{rank}")[0]
                for n in (4096, 8192, 16384)
            ]
            lane = MegaPreAttentionWorkspace(group, "musa", max_bytes=33 << 20)
            with pytest.raises(RuntimeError, match="capacity"):
                run_candidate(oversized, workspace=lane)
            for inputs in (small, large):
                run_candidate(inputs, workspace=lane)
            torch.musa.synchronize()
            # Exercise the signed 32-bit boundary without billions of launches.
            # TP2 has identical local and remote queue lengths.
            dist.barrier()
            epoch = (1 << 31) - 1
            for (send, _, compute, work, _), counters in lane._counters.items():
                counters.ticket.fill_((send + compute) * epoch)
                counters.signals.fill_(epoch)
                counters.compute_queues.fill_(work * epoch)
            torch.musa.synchronize()
            dist.barrier()
            # Both shapes fit in a single 32 MiB inbox plus their counters.
            assert 32 << 20 < lane.allocated_bytes <= 33 << 20
            graphs = [capture_musa_candidate(x, workspace=lane) for x in (small, large)]
            with pytest.raises(RuntimeError, match="largest shape"):
                run_candidate(oversized, workspace=lane)
            other = MegaPreAttentionWorkspace(group, "musa")
            stream = torch.musa.Stream()
            with torch.musa.stream(stream):
                with pytest.raises(RuntimeError, match="each execution stream"):
                    run_candidate(small, workspace=lane)
                run_candidate(small, workspace=other)
            torch.musa.synchronize()
            for index in (0, 1, 0, 1):
                inputs = (small, large)[index]
                inputs.hidden.mul_(-0.75)
                reference_cache = torch.full_like(inputs.cache, 0.375)
                expected = independent_reference(
                    replace(inputs, cache=reference_cache), None, reference_group=group
                )
                inputs.cache.fill_(0.375)
                graph, actual = graphs[index]
                graph.replay()
                torch.musa.synchronize()
                check_outputs(actual, expected, inputs.cache, reference_cache)
            for graph, _ in graphs:
                graph.reset()
            for owner in (lane, other):
                owner.close()
                assert owner.allocated_bytes == 0
                with pytest.raises(RuntimeError, match="closed"):
                    run_candidate(small, workspace=owner)
        finally:
            dist.destroy_process_group()

    def _run_musa_worker(worker, tp, *args):
        require_musa(tp)
        from torch import multiprocessing as mp

        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(worker, nprocs=tp, args=(tp, f"file://{directory}/store", *args))

    @pytest.mark.parametrize(
        "tp,tokens,model_dims,backend,edge",
        [
            (2, 4096, (2048, 16, 2), "mccl", False),
            (2, 8192, (5120, 24, 4), "gloo", False),
            (2, 16384, (2048, 16, 2), "gloo", True),
            (2, 32768, (5120, 24, 4), "mccl", False),
            (4, 8192, (2048, 16, 2), "mccl", False),
            (4, 16384, (2048, 16, 2), "gloo", False),
            (4, 16384, (5120, 24, 4), "gloo", True),
            (4, 16896, (2048, 16, 2), "gloo", False),  # 33 row tiles per rank
            (4, 32768, (5120, 24, 4), "mccl", False),
        ],
    )
    def test_megapreattention_musa_single_kernel(tp, tokens, model_dims, backend, edge):
        _run_musa_worker(_musa_graph_worker, tp, tokens, model_dims, backend, edge)

    def test_megapreattention_musa_workspace():
        _run_musa_worker(_musa_workspace_worker, 2)
