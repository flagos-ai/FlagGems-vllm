# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""SDK specialization of eager TLE Raw bindings for PPU MegaMHC."""

import hashlib
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from triton._C.libtriton import llvm
from triton._C.libtriton.tle.llvm import parse_llvm_ir
from triton.experimental.tle.raw.ppu.runtime import (
    PPUJITFunction,
    _disguise_ppu_intrinsics,
)

_SOURCE = Path(__file__).with_suffix(".cu")
_COMDAT = re.compile(r" comdat(?:\([^)]*\))?(?=\s|,|$)")
_LIFETIME = re.compile(r"\s*(?:tail )?call void @llvm\.lifetime\.(?:start|end)\.")
_NOALIAS_DECL = re.compile(
    r"\s*(?:tail )?call void @llvm\.experimental\.noalias\.scope\.decl\("
)
_SCOPED_ALIAS = re.compile(r", !(?:alias\.scope|noalias) !\d+")


def _device_entry():
    """The implementation is the selected device symbol in megamhc_raw.cu."""


def _run_sdk(command, source):
    result = subprocess.run(command, input=source, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(
            f"PPU MegaMHC Raw {Path(command[0]).name} failed:\n{result.stderr}"
        )
    return result.stdout


class _MegaMHCRaw(PPUJITFunction):
    def __init__(self, sdk, symbol, definitions, optimize):
        super().__init__(_device_entry, file=_SOURCE, extern_func_name=symbol)
        self.sdk = sdk
        self.definitions = definitions
        self.optimize = optimize
        # The SDK and macro values affect the Raw body passed as a constexpr.
        digest = hashlib.sha256(self.code.encode() + Path(__file__).read_bytes())
        digest.update(repr((symbol, definitions, optimize)).encode())
        version = sdk / "VERSION.txt"
        if version.is_file():
            digest.update(version.read_bytes())
        for tool in ("clang++", "opt") if optimize else ("clang++",):
            path = sdk / "bin" / tool
            stat = path.stat()
            digest.update(
                repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode()
            )
        self.cache_key = digest.hexdigest()
        self.__triton_tle_raw_source_cache_key__ = self.cache_key

    def __repr__(self):
        return f"MegaMHCRaw({self.cache_key})"

    @lru_cache(maxsize=128)
    def _device_ir(self):
        sdk = self.sdk
        clang = [
            str(sdk / "bin" / "clang++"),
            "-x",
            "hggc",
            "--hggc-device-only",
            "--cuda-gpu-arch=ppu001",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-fgpu-rdc",
            "-emit-llvm",
            "-S",
            "-I",
            str(sdk / "include"),
            "-I",
            str(sdk / "CUDA_SDK" / "include"),
            "-Xclang",
            "-fno-cuda-host-device-constexpr",
            "-D___HGGC_CG_HELPER_H___",
            "-D__CUDACC_RDC__",
        ]
        if self.optimize:
            clang.extend(("-Xclang", "-disable-lifetime-markers"))
        clang.extend(f"-D{name}={value}" for name, value in self.definitions)
        clang.extend(("-", "-o", "-"))
        device_ir = _run_sdk(clang, self.code)

        if self.optimize:
            # Promote SIMD temporaries before LLVM IR is imported into MLIR.
            # TLE Raw imports the selected device function as a region.
            device_ir = "\n".join(
                _COMDAT.sub("", line)
                for line in device_ir.splitlines()
                if not (line.startswith("$") and " = comdat " in line)
                and not _LIFETIME.match(line)
            )
            opt = [
                str(sdk / "bin" / "opt"),
                "-S",
                "-passes=default<O3>",
                "-o",
                "-",
                "-",
            ]
            device_ir = _run_sdk(opt, device_ir + "\n")
            # FlagTree's LLVM importer cannot materialize noalias scope
            # declarations. Drop their assumptions from memory operations too.
            device_ir = "\n".join(
                _SCOPED_ALIAS.sub("", line)
                for line in device_ir.splitlines()
                if not _NOALIAS_DECL.match(line)
            )
        return _disguise_ppu_intrinsics(device_ir + "\n")

    def make_llvm(self, mlir_context):
        return str(parse_llvm_ir(self._device_ir(), llvm.context(), mlir_context))


@lru_cache(maxsize=2)
def raw_post(sdk, streams):
    return _MegaMHCRaw(
        sdk, f"megamhc_post_{streams}", (("MEGAMHC_POST_STREAMS", streams),), False
    )


@lru_cache(maxsize=128)
def raw_simt(sdk, warps, streams, rows, hidden, has_norm):
    definitions = (
        ("MEGAMHC_SIMT_WARPS", warps),
        ("MEGAMHC_SIMT_STREAMS", streams),
        ("MEGAMHC_SIMT_ROWS", rows),
        ("MEGAMHC_SIMT_HIDDEN", hidden),
        ("MEGAMHC_SIMT_HAS_NORM", int(has_norm)),
    )
    return _MegaMHCRaw(sdk, f"megamhc_simt_{warps}_{streams}_{rows}", definitions, True)
