# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact ``float8_e4m3fn`` encoding in plain Triton arithmetic.

Several vendor Triton ports cannot cast to ``tl.float8e4nv``: the dtype is
missing from the port, or -- as on PPU with SDK 2.0.0 -- the emitted fp8
conversion inline asm is rejected by the vendor assembler. The fused ops still
have to write real e4m3fn bytes, so this helper reproduces torch's own
round-to-nearest-even + saturate-to-448 rule with integer ops plus a
magic-number float add (see the subnormal branch below) and returns the bit
pattern, letting the kernel store ``uint8`` (a bit-identical view of the fp8
tensor).
"""

import triton
import triton.language as tl

FP8_E4M3_MAX = tl.constexpr(448.0)


@triton.jit
def fp8_e4m3fn_bits(x, barrier: tl.constexpr = True):
    """Bit pattern (int32, low 8 bits) of ``x`` as ``float8_e4m3fn``.

    ``barrier`` keeps the materialisation barrier described below.  It is
    required wherever the backend may reassociate the ``* 512`` into the
    caller's division (MUSA with FlagTree 3.6 is the measured case), and it is
    identity over the encoder's domain elsewhere.  Backends that tile the
    quotient tightly -- Ascend 910B4 lowers the same arithmetic without the
    reassociation and the barrier costs 10-17% of the MUSA/Ascend MLA kernel
    there -- pass ``barrier=False``.
    """
    # Materialise the incoming float before any arithmetic.  Callers pass a
    # quotient (``q / kv_cache_scale``); when the compiler is allowed to
    # reassociate, it folds the ``* 512`` below back into that division as
    # ``q * (512 / s)``, which rounds differently and shifts the subnormal byte
    # by one code (measured on MUSA + FlagTree 3.6: 128,049 / 262,144 wrong
    # subnormal bytes once the quotient had no other reader).  The clamp pair
    # and the bitcast round-trip are both identity over the encoder's domain and
    # neither can be fused into a multiply, so the quotient is rounded exactly
    # once, as torch does.
    #
    # The NaN mask has to be taken *before* the clamp: min/max lower to
    # maxNum/minNum, which fold a NaN into -FLT_MAX, and then neither the mask
    # nor the sign can be recovered.  Keeping the min/max pair rather than a
    # bare select is deliberate -- on MUSA a select around FLT_MAX is folded
    # back to minnum (losing the materialisation barrier, 69/197 wrong subnormal
    # bytes) and makes llc abort on `llvm.musa.cmp.movc.olt.f.bst2.src0` in
    # `_fused_q_kernel`; `where(mask, x, clamp(x))` keeps both properties.
    is_nan = x != x
    if barrier:
        x = tl.where(
            is_nan,
            x,
            tl.minimum(tl.maximum(x, -3.4028234663852886e38), 3.4028234663852886e38),
        )
        x = x.to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)

    x32 = x.to(tl.int32, bitcast=True)
    sign = (x32 >> 24) & 0x80
    a = tl.minimum(tl.abs(x), FP8_E4M3_MAX)
    b = a.to(tl.int32, bitcast=True)
    ea = (b >> 23) & 0xFF
    ma = b & 0x7FFFFF

    # Normal range (a >= 2**-6): round the 23-bit mantissa to 3 bits,
    # ties-to-even, carrying into the exponent field (bias 7).
    # 23 -> 3 mantissa bits: add (2**19 - 1) + lsb, then drop the low 20 bits
    # (ties-to-even, since the +lsb makes an exact tie round up only when the
    # retained mantissa is odd).
    rnd = ma + 0x7FFFF + ((ma >> 20) & 1)
    rcarry = rnd >> 23
    rmant = (rnd >> 20) & 0x7
    rexp = ea - 120 + rcarry
    # 0x7F is NaN, so the largest finite byte is 0x7E (=448); clamping the
    # encoded byte also covers the exponent carry that lands in 0x80+.
    normal = tl.minimum((rexp << 3) | rmant, 0x7E)

    # Subnormal range: the encoded value is m * 2**-9 for m in 0..8, so the byte
    # is round(a * 2**9) with ties-to-even -- exactly what a magic-number float
    # add produces: 1.5 * 2**23 has ulp 1, so ``a * 512 + 1.5 * 2**23`` rounds
    # the product to an integer and the sum's bit pattern is ``0x4B400000 + m``
    # (a * 512 <= 448 * 512 = 2**18, far below the 2**23 the adder can absorb),
    # so subtracting the base recovers m. Values below 2**-10 give
    # a * 512 < 0.5 and round to 0 on their own.
    #
    # Multiply and add are vector ops. The previous form -- ``one << (s - 1)``
    # and ``(sig + (half - 1) + ((sig >> s) & 1)) >> s`` with s = 141 - ea --
    # is three *variable* shifts, which Triton-Ascend lowers to scalar code:
    # measured on 910B4 (4M elements, tile 4096) that form costs 1.79 ns/element
    # against 0.044 for this one, and inside the fused_q kernel it also
    # de-vectorises the surrounding loop.
    u = a * 512.0 + 12582912.0
    m = u.to(tl.int32, bitcast=True) - 0x4B400000

    bits = tl.where(ea >= 121, normal, m)
    # Saturation, not NaN: every finite input above 448 encodes as +-448 (the
    # clamp above already produces that) and only a genuine NaN becomes 0x7F,
    # keeping its sign bit like torch's cast does.
    bits = tl.where(is_nan, 0x7F, bits)
    return sign | bits
