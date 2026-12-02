#!/usr/bin/env python3
"""Validate `flaggems_vllm.utils.fp8_encode.fp8_e4m3fn_bits` against torch.

Vendor-neutral: the tensors live on the device FlagGems selected
(`flaggems_vllm.runtime.torch_device_fn`, i.e. ``torch.cuda`` / ``torch.musa`` /
``torch.npu`` / ...), and every read-back is preceded by that backend's
``synchronize()`` so a result is never observed half-written.  Override the
device with ``--device <name>`` or ``$FP8_CHECK_DEVICE``.

Compares the kernel-produced bit patterns with torch's own
``.to(torch.float8_e4m3fn).view(torch.uint8)`` over a grid that covers normals,
ties, subnormals, saturation and both signs.
"""
import argparse
import os
import sys

import torch
import triton
import triton.language as tl

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits


@triton.jit
def _enc_kernel(x_ptr, o_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    x = tl.load(x_ptr + off, mask=m)
    tl.store(o_ptr + off, fp8_e4m3fn_bits(x).to(tl.uint8), mask=m)


@triton.jit
def _enc_quotient_kernel(x_ptr, s_ptr, o_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    """Encode ``x / s`` with the quotient feeding nothing but the encoder.

    This is the call site that broke: the fused ops store ``q / kv_cache_scale``
    straight into the cache, so the quotient has no other reader and an
    aggressive compiler folds the encoder's ``* 512`` back into the division.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    x = tl.load(x_ptr + off, mask=m)
    q = x / tl.load(s_ptr)
    tl.store(o_ptr + off, fp8_e4m3fn_bits(q).to(tl.uint8), mask=m)


def _gems_device_name():
    """Flaggems_vllm.device is a plain string ('musa', 'cuda', ...) on recent builds."""
    dev = flaggems_vllm.device
    return dev if isinstance(dev, str) else getattr(dev, "name", str(dev))


def _select_device(requested):
    """Return (device_name, torch.<device> module) for this run."""
    name = requested or os.environ.get("FP8_CHECK_DEVICE") or "auto"
    if name == "auto":
        name = _gems_device_name()
        torch_fn = torch_device_fn
    else:
        torch_fn = getattr(torch, name, None)
        if torch_fn is None:
            raise SystemExit(
                f"--device {name}: torch has no torch.{name}; "
                f"FlagGems detected {_gems_device_name()!r}"
            )
    is_available = getattr(torch_fn, "is_available", None)
    if name != "cpu" and callable(is_available) and not is_available():
        raise SystemExit(f"--device {name}: device is not available on this host")
    return name, torch_fn


def _sync_fn(name, torch_fn):
    """Return (callable, label) for the device's synchronize(), or a no-op."""
    sync = getattr(torch_fn, "synchronize", None)
    if callable(sync):
        return sync, f"torch.{name}.synchronize()"
    return (lambda: None), "no-op"


def run(x, sync):
    n = x.numel()
    o = torch.empty(n, dtype=torch.uint8, device=x.device)
    _enc_kernel[(triton.cdiv(n, 256),)](x.reshape(-1), o, N=n, BLOCK=256)
    sync()
    return o


def expected(x, fp8):
    """e4m3fn bytes under vLLM's saturate-to-448 rule.

    ``Tensor.to(float8_e4m3fn)`` is release dependent: torch 2.11 turns values
    past the 464 midpoint into NaN, 2.13 saturates like ``__NV_SATFINITE``.
    vLLM's own cast saturates, so the expectation is clamped first and only a
    genuine NaN stays NaN (sign preserved by feeding the original NaN through).
    """
    clamped = torch.where(x != x, x, x.clamp(-448.0, 448.0))
    return clamped.to(fp8).view(torch.uint8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default=None,
        help="cuda | musa | npu | cpu (default: auto, i.e. the FlagGems device; "
        "also settable with $FP8_CHECK_DEVICE)",
    )
    args = parser.parse_args(argv)

    name, torch_fn = _select_device(args.device)
    sync, sync_label = _sync_fn(name, torch_fn)
    print(
        f"device={name} synchronized={sync_label} "
        f"torch={torch.__version__} triton={triton.__version__}",
        flush=True,
    )

    torch.manual_seed(0)
    fp8 = torch.float8_e4m3fn
    vals = []

    # dense sweep incl. saturation and both signs
    vals.append(torch.linspace(-600.0, 600.0, 48001))
    # all representable e4m3 values and their half-ulp midpoints (ties)
    byte = torch.arange(256, dtype=torch.uint8).view(fp8).to(torch.float32)
    finite = byte[torch.isfinite(byte)]
    vals.append(finite)
    nxt = torch.nextafter(finite, torch.full_like(finite, float("inf")))
    vals.append((finite + nxt) / 2)
    vals.append(-(finite + nxt) / 2)
    # subnormal region and exact powers of two
    vals.append(torch.logspace(-12, 0, 4001))
    vals.append(-torch.logspace(-12, 0, 4001))
    vals.append(torch.tensor([0.0, -0.0, 1.0, -1.0, 448.0, -448.0, 2.0**-9, 2.0**-10]))
    # Fixed regression: finite overflow saturates to +-448 (0x7e/0xfe) while a
    # genuine NaN keeps its NaN byte (+NaN 0x7f, -NaN 0xff), even though the
    # encoder's materialise clamp lowers to maxNum/minNum on some backends.
    # ``inf``/``-inf`` saturate (0x7e/0xfe) -- they are not NaN.
    vals.append(
        torch.tensor(
            [
                448.0,
                -448.0,
                464.0,
                -464.0,
                466.0,
                -466.0,
                600.0,
                -600.0,
                1e30,
                -1e30,
                float("nan"),
                -float("nan"),
                float("inf"),
                float("-inf"),
            ]
        )
    )

    x = torch.cat(vals).to(torch.float32).to(name)
    want = expected(x, fp8)
    got = run(x, sync)
    rc = 0
    # Also exercise the quotient call site: scale the same values so the
    # subnormal band stays populated after the division.
    scale = torch.tensor([0.5], dtype=torch.float32, device=x.device)
    out = torch.empty(x.numel(), dtype=torch.uint8, device=x.device)
    _enc_quotient_kernel[(triton.cdiv(x.numel(), 256),)](
        x.contiguous(), scale, out, N=x.numel(), BLOCK=256
    )
    sync()
    want_q = expected(x / scale, fp8)
    bad_q = (want_q != out).nonzero().flatten()
    print(f"quotient call site: n={x.numel()} mismatches={bad_q.numel()}")
    if bad_q.numel():
        for i in bad_q[:12].tolist():
            print(
                f"  x={x[i].item():.9g} want=0x{want_q[i].item():02x} "
                f"got=0x{out[i].item():02x}"
            )
        rc = 1
    else:
        print("FP8 QUOTIENT CALL SITE OK (bit-exact vs torch)")
    bad = (want != got).nonzero().flatten()
    print(f"n={x.numel()} mismatches={bad.numel()}")
    if bad.numel():
        idx = bad[:12].cpu()
        for i in idx.tolist():
            print(
                f"  x={x[i].item():.9g} want=0x{want[i].item():02x} ({want[i].item()}) "
                f"got=0x{got[i].item():02x} ({got[i].item()})"
            )
        return 1
    print("FP8 ENCODE OK (bit-exact vs torch)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
