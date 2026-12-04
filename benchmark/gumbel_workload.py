# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Device-independent Gumbel fixtures and CPU expectations, shared with collection.

No reference loading or vendor selection belongs in this module. The first 16
cases preserve the NVIDIA collector's input/config identity. Feature cases use
an independent CPU oracle and keep all setup/reset/checks outside timing.
"""

import copy
import math
from functools import lru_cache

import torch

OP_NAME = "gumbel_sample"
DTYPES = [torch.float32]
IS_INPLACE = False
MUTATED_INPUTS = ()
TIMING_PROTOCOL = "triton-do-bench-no-graph-25ms-warmup-100ms-median"
NATIVE_SOURCE = {
    "repository": "https://github.com/vllm-project/vllm",
    "commit": "0ef2a95cc861adfae9a92ba104bdfd40ede8cbaa",
    "callable": "vllm.v1.worker.gpu.sample.gumbel.gumbel_sample",
}


SHAPES = (
    (1, 127),
    (1, 1024),
    (4, 4097),
    (16, 32000),
    (64, 32768),
    (1, 128256),
    (16, 128256),
    (128, 151936),
)


SEED = 0x123456789ABCDEF


_KAT_INPUTS = (
    (0, 0, 0, 0x8134CDF8, 0xD28AD962),
    (1, 2, 3, 0x23B53F91, 0xE3AAF818),
    (-1, 17, 1023, 0xC8C13C14, 0xD223C51C),
    (0x123456789ABCDEF, 123456789, 199999, 0x5DDE974F, 0x0547D2FE),
    (-(1 << 63), 1 << 30, 4096, 0xF1A9355B, 0x3AED160F),
    ((1 << 63) - 1, (1 << 30) + 7, 0xFFFFFFFF, 0xD952F9AA, 0x49E8EA7F),
)


_MIN_WINNER_MARGIN = 2e-3


def grid():
    return [
        {"shape": [n, v], "temperature": temperature}
        for n, v in SHAPES
        for temperature in (0.0, 0.8)
    ]


def _case(binding, dtype=torch.float32):
    shape = tuple(binding["shape"])
    temperature = binding["temperature"]
    if shape not in SHAPES or temperature not in (0.0, 0.8):
        raise ValueError(f"outside frozen gumbel performance grid: {binding}")
    if dtype != torch.float32:
        raise ValueError("gumbel native performance coverage is FP32 only")
    return *shape, temperature


def key_shape(binding):
    n, v, temperature = _case(binding)
    key = f"n{n}_v{v}_t{'0' if temperature == 0 else '08'}"
    return key + ("_" + binding["feature"] if binding.get("feature") else "")


def config(binding, dtype):
    """Static JSON identity; runtime paths and qualification live separately."""
    n, v, temperature = _case(binding, dtype)

    def tensor(shape, dt, stride, values):
        return {"shape": shape, "dtype": str(dt), "stride": stride, "values": values}

    result = {
        "schema_version": 3,
        "case_key": key_shape(binding),
        "inputs": {
            "logits": tensor(
                [n, v],
                dtype,
                [v if n == 1 else 0, 1],
                "CPU int64 arange(V)*37%101 -> FP32 / 10; to(device); expand(N,V)",
            ),
            "expanded_idx_mapping": tensor([n], torch.int32, [1], "all zero"),
            "temperature": tensor([1], torch.float32, [1], [temperature]),
            "seed": tensor([1], torch.int64, [1], [SEED]),
            "pos": tensor([n], torch.int64, [1], "arange(N)"),
            "apply_temperature": True,
            "is_drafting": False,
            "use_fp64": False,
            "logits_cache": None,
            "logits_cache_col": None,
            "logits_cache_source": None,
            "logits_cache_row_mapping": None,
            "bias": None,
        },
        "outputs": {"shape": [n], "dtype": "torch.int64", "stride": [1]},
        "mutation": [],
        "rng": "Murmur3 fixed explicit seed/pos; identical stream replay; no generator advance",
        "semantic_reference": copy.deepcopy(NATIVE_SOURCE),
        "timing_protocol": TIMING_PROTOCOL,
        "timing": {
            "timer": "triton.testing.do_bench",
            "warmup_ms": 25,
            "rep_ms": 100,
            "return_mode": "median",
            "graph": False,
            "unit": "ms",
            "scope": "operator allocation + launches + combine; events may include host gaps",
            "reset": "none; immutable input and stateless RNG replay",
        },
    }
    feature = binding.get("feature")
    if feature:
        result["feature"] = feature
        result["inputs"]["is_drafting"] = feature == "draft"
        if feature == "cache_source_col0":
            result["inputs"]["expanded_idx_mapping"]["values"] = "arange(N)"
            for name in ("temperature", "seed"):
                result["inputs"][name]["shape"] = [n]
                result["inputs"][name]["values"] = [
                    temperature if name == "temperature" else SEED
                ] * n
            result["inputs"]["logits_cache"] = tensor(
                [n, 2, v + 3], dtype, [2 * (v + 3), v + 3, 1], "sentinel -77"
            )
            result["inputs"]["logits_cache_col"] = tensor([], torch.int32, [], 0)
            result["inputs"]["logits_cache_source"] = tensor(
                [n, v], dtype, [v, 1], "(arange(N*V)*17%31)-15"
            )
            result["mutation"] = ["logits_cache[:,0,:V] <- logits_cache_source"]
            result["timing"]["reset"] = (
                "outside timing: sentinel -77; timed repeated writes are idempotent, "
                "cache never read and never aliases inputs"
            )
        elif feature == "bias":
            result["inputs"]["bias"] = tensor(
                [n, v], dtype, [v, 1], "(arange(N*V)*7%13)/10"
            )
    return result


def build_inputs(binding, dtype, device):
    """Build seven candidate arguments; never execute a reference implicitly."""
    n, v, temperature = _case(binding, dtype)
    feature = binding.get("feature")
    cpu_logits = ((torch.arange(v, device="cpu") * 37) % 101).float() / 10
    logits = cpu_logits.to(device).expand(n, v)
    requests = n if feature == "cache_source_col0" else 1
    mapping = (
        torch.arange(n, dtype=torch.int32, device=device)
        if requests == n
        else torch.zeros(n, dtype=torch.int32, device=device)
    )
    args = (
        logits,
        mapping,
        torch.full((requests,), temperature, dtype=torch.float32, device=device),
        torch.full((requests,), SEED, dtype=torch.int64, device=device),
        torch.arange(n, dtype=torch.int64, device=device),
        True,
        feature == "draft",
    )
    kwargs = {}
    if feature == "cache_source_col0":
        source = ((torch.arange(n * v) * 17) % 31 - 15).float().reshape(n, v)
        kwargs = {
            "logits_cache": torch.full((n, 2, v + 3), -77, dtype=dtype, device=device),
            "logits_cache_col": torch.tensor(0, dtype=torch.int32, device=device),
            "logits_cache_source": source.to(device),
        }
    elif feature == "bias":
        bias = ((torch.arange(n * v) * 7) % 13).float().reshape(n, v) / 10
        kwargs["bias"] = bias.to(device)
    elif feature not in (None, "draft"):
        raise ValueError(f"unknown gumbel feature: {feature}")
    return args, kwargs


def _reference_murmur3(seed, position, offsets, domain=0):
    """Vectorized unsigned integer oracle, independent of any Triton helper."""
    import numpy as np

    mask = np.uint64(0xFFFFFFFF)
    h = np.full(np.shape(offsets), domain, dtype=np.uint64)
    seed = int(seed) & ((1 << 64) - 1)
    for word in (seed & 0xFFFFFFFF, seed >> 32, int(position) & 0xFFFFFFFF, offsets):
        k = np.asarray(word, dtype=np.uint64)
        k = (k * np.uint64(0xCC9E2D51)) & mask
        k = ((k << np.uint64(15)) | (k >> np.uint64(17))) & mask
        h ^= (k * np.uint64(0x1B873593)) & mask
        h = ((h << np.uint64(13)) | (h >> np.uint64(19))) & mask
        h = (h * np.uint64(5) + np.uint64(0xE6546B64)) & mask
    h ^= np.uint64(16)
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & mask
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & mask
    return (h ^ (h >> np.uint64(16))).astype(np.uint32)


def _check_known_answers():
    for seed, pos, offset, first, second in _KAT_INPUTS:
        for domain, expected in ((0, first), (0x9E3779B9, second)):
            assert int(_reference_murmur3(seed, pos, offset, domain)) == expected
            assert (
                int(_reference_murmur3(seed, pos + (1 << 32), offset, domain))
                == expected
            )


def _reference_winners(
    logits, mapping, temperature, seeds, positions, *, is_drafting=False
):
    """Return independent FP32 winners and mathematical winner margins.

    log1p is evaluated in FP64 and rounded into the FP32 score. The existing
    contract's 2e-3 stable-winner margin guards compiler log/div differences;
    qualification rejects an ambiguous row rather than dropping it.
    """
    import numpy as np

    _check_known_answers()
    expected, margins = [], []
    keys = np.arange(logits.shape[1], dtype=np.uint64)
    for row, request in enumerate(mapping):
        values = np.asarray(logits[row], dtype=np.float32)
        temp = np.float32(temperature[int(request)])
        if temp == 0:
            # np.argmax returns the first maximum, including repeated maxima.
            expected.append(int(np.argmax(values)))
            margins.append(None)
            continue
        hashed = _reference_murmur3(
            int(seeds[int(request)]),
            int(positions[row]) + ((1 << 30) if is_drafting else 0),
            keys,
        )
        uniform = (hashed >> 16).astype(np.float32) * np.float32(2.0**-16)
        uniform += (
            (hashed & 0xFFFF).astype(np.float32) + np.float32(0.5)
        ) * np.float32(2.0**-32)
        with np.errstate(divide="ignore"):
            noise = -np.log(-np.log1p(-uniform.astype(np.float64)))
        scores = (values / temp + noise).astype(np.float32)
        winner = int(np.argmax(scores))
        top = np.partition(scores, -2)[-2:]
        margin = float(np.max(top) - np.min(top))
        if not margin > _MIN_WINNER_MARGIN:
            raise ValueError(
                f"independent oracle has ambiguous row {row}: margin={margin}"
            )
        expected.append(winner)
        margins.append(margin)
    return expected, margins


@lru_cache(maxsize=32)
def _expected_ids(n, v, temperature, feature=None):
    import numpy as np

    values = ((np.arange(v, dtype=np.int64) * 37) % 101).astype(
        np.float32
    ) / np.float32(10)
    values = np.broadcast_to(values, (n, v))
    if feature == "bias":
        bias = ((np.arange(n * v) * 7) % 13).astype(np.float32).reshape(
            n, v
        ) / np.float32(10)
        values = (values + bias).astype(np.float32)
    winners, _ = _reference_winners(
        values,
        np.zeros(n, dtype=np.int32),
        np.array([temperature], dtype=np.float32),
        np.array([SEED], dtype=np.int64),
        np.arange(n, dtype=np.int64),
        is_drafting=feature == "draft",
    )
    return tuple(winners)


def expected_ids(binding):
    """Independent CPU winners for this frozen 16-case performance and feature cases."""
    return list(_expected_ids(*_case(binding), binding.get("feature")))


def _tensor_snapshot(tensor):
    return (
        (
            list(tensor.shape),
            list(tensor.stride()),
            str(tensor.dtype),
            str(tensor.device),
            tensor.data_ptr(),
        ),
        tensor.detach().cpu().clone(),
    )


def _check_inputs(binding, args, kwargs):
    n, v, temperature = _case(binding, args[0].dtype)
    if len(args) != 7 or kwargs or args[5:] != (True, False):
        raise ValueError(
            "native qualification requires the frozen seven-argument no-cache call"
        )
    cfg = config(binding, args[0].dtype)
    names = ("logits", "expanded_idx_mapping", "temperature", "seed", "pos")
    for tensor, name in zip(args[:5], names):
        expected = cfg["inputs"][name]
        actual = (list(tensor.shape), list(tensor.stride()), str(tensor.dtype))
        if actual != (expected["shape"], expected["stride"], expected["dtype"]):
            raise ValueError(
                f"native input metadata differs from config: {name}: {actual}"
            )
        if tensor.device != args[0].device:
            raise ValueError("native input devices differ")
    snapshots = [_tensor_snapshot(tensor) for tensor in args[:5]]
    cpu = [snapshot[1] for snapshot in snapshots]
    values = ((torch.arange(v, device="cpu") * 37) % 101).float() / 10
    expected = (
        values.expand(n, v),
        torch.zeros(n, dtype=torch.int32),
        torch.tensor([temperature], dtype=torch.float32),
        torch.tensor([SEED], dtype=torch.int64),
        torch.arange(n, dtype=torch.int64),
    )
    if any(not torch.equal(actual, wanted) for actual, wanted in zip(cpu, expected)):
        raise ValueError("native input values differ from frozen trajectory")
    return snapshots


class Case:
    """Inputs plus independent expectations; one instance per measured side."""

    def __init__(self, binding, device, *, inputs=None):
        self.binding = binding
        self.args, self.kwargs = (
            build_inputs(binding, torch.float32, device) if inputs is None else inputs
        )
        self.device = self.args[0].device
        self.device_api = getattr(torch, self.device.type)
        self.expected = expected_ids(binding)
        self.readonly = list(self.args[:5]) + [
            value for name, value in self.kwargs.items() if name != "logits_cache"
        ]
        self.saved = (
            [_tensor_snapshot(tensor) for tensor in self.readonly]
            if inputs is None
            else _check_inputs(binding, self.args, self.kwargs)
        )
        self.cpu_rng = torch.get_rng_state().clone()
        self.device_rng = self.device_api.get_rng_state(self.device).clone()
        self.cache = self.kwargs.get("logits_cache")
        self.expected_cache = None
        if self.cache is not None:
            n, v, _ = _case(binding)
            self.expected_cache = torch.full((n, 2, v + 3), -77, dtype=torch.float32)
            # Independently construct the source, including untouched padding/col1.
            source = ((torch.arange(n * v) * 17) % 31 - 15).float().reshape(n, v)
            self.expected_cache[:, 0, :v] = source

    def check_state(self):
        for tensor, (metadata, contents) in zip(self.readonly, self.saved):
            current, values = _tensor_snapshot(tensor)
            if current != metadata or not torch.equal(values, contents):
                raise AssertionError("gumbel mutated a read-only input")
        if not torch.equal(self.cpu_rng, torch.get_rng_state()) or not torch.equal(
            self.device_rng, self.device_api.get_rng_state(self.device)
        ):
            raise AssertionError("gumbel advanced a default RNG state")
        if self.cache is not None and not torch.equal(
            self.cache.cpu(), self.expected_cache
        ):
            raise AssertionError(
                "gumbel full cache differs from independent CPU expectation"
            )

    def qualify(self, op, args, *, different_rng=False, allow_accuracy_warning=False):
        outputs = []
        for _ in range(2):
            if self.cache is not None:
                # No cache reads and no aliases: resetting is qualification-only.
                self.cache.fill_(-77)
            result = op(*args, **self.kwargs)
            self.device_api.synchronize(self.device)
            n, v, _ = _case(self.binding)
            if (
                not isinstance(result, torch.Tensor)
                or result.dtype != torch.int64
                or result.shape != (n,)
                or result.device != self.device
            ):
                raise AssertionError("gumbel output metadata differs")
            tokens = result.cpu().tolist()
            if any(token < 0 or token >= v for token in tokens):
                raise AssertionError("gumbel token is outside vocabulary range")
            outputs.append(tokens)
            self.check_state()
        if outputs[0] != outputs[1]:
            raise AssertionError("gumbel fixed-input replay changed")
        wrong = not different_rng and outputs[0] != self.expected
        if wrong and not allow_accuracy_warning:
            raise AssertionError(
                f"gumbel differs from CPU oracle: {outputs[0]} != {self.expected}"
            )
        return {
            "status": "accuracy_warning" if wrong else "passed",
            "oracle": (
                "fixed-input replay; different RNG"
                if different_rng
                else "independent CPU Murmur3/argmax"
            ),
            "oracle_winners": None if different_rng else self.expected,
            "native_winners": outputs[0],
            "replay": "passed: two identical calls",
            "inputs_and_default_rng_immutable": True,
            "full_cache_checked": self.cache is not None,
        }


@lru_cache(maxsize=None)
def categorical_probe(op, device):
    """Outside timing once per callable/device; reject constant/uniform outputs."""
    n, temperature = 2048, 0.8
    args = (
        torch.tensor(
            [[0.0, temperature * math.log(3)]], dtype=torch.float32, device=device
        ).expand(n, 2),
        torch.zeros(n, dtype=torch.int32, device=device),
        torch.tensor([temperature], dtype=torch.float32, device=device),
        torch.tensor([SEED], dtype=torch.int64, device=device),
        torch.arange(n, dtype=torch.int64, device=device),
        True,
    )
    saved = [_tensor_snapshot(tensor) for tensor in args[:5]]
    api = getattr(torch, args[0].device.type)
    cpu_rng, device_rng = (
        torch.get_rng_state().clone(),
        api.get_rng_state(device).clone(),
    )
    output = op(*args)
    if (
        not isinstance(output, torch.Tensor)
        or output.dtype != torch.int64
        or output.shape != (n,)
        or output.device != args[0].device
    ):
        raise AssertionError("categorical probe metadata differs")
    tokens = output.cpu().tolist()
    for tensor, (metadata, contents) in zip(args[:5], saved):
        current, values = _tensor_snapshot(tensor)
        if current != metadata or not torch.equal(values, contents):
            raise AssertionError("categorical probe mutated input")
    if not torch.equal(cpu_rng, torch.get_rng_state()) or not torch.equal(
        device_rng, api.get_rng_state(device)
    ):
        raise AssertionError("categorical probe advanced default RNG")
    fraction = tokens.count(1) / n
    # >7 binomial standard deviations at p=.75; fixed before device execution.
    if any(token not in (0, 1) for token in tokens) or not 0.68 <= fraction <= 0.82:
        raise AssertionError(f"categorical probe failed: token1 fraction={fraction}")
    return {
        "samples": n,
        "token1_fraction": fraction,
        "expected_probability": 0.75,
        "accepted_interval": [0.68, 0.82],
    }
