# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Collective, fine-grained HIP IPC storage for the gfx938 peer protocol."""

import ctypes as ct
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist


@functools.lru_cache(maxsize=1)
def _library():
    hipcc = shutil.which("hipcc")
    if hipcc is None:
        raise RuntimeError("FP8 MegaMoE requires hipcc from the DTK toolchain")

    from triton.runtime.cache import get_cache_manager

    source = Path(__file__).with_name("ipc_workspace.hip")
    compiler = Path(hipcc).resolve()
    digest = hashlib.sha256(source.read_bytes())
    digest.update(f"{compiler}:{compiler.stat().st_mtime_ns}".encode())
    cache = get_cache_manager(digest.hexdigest())
    name = "megamoe_hip_ipc.so"
    path = cache.get_file(name)
    if path is None:
        with tempfile.TemporaryDirectory(prefix="megamoe-hip-") as directory:
            output = Path(directory) / name
            subprocess.run(
                [
                    hipcc,
                    "-x",
                    "hip",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "--offload-arch=gfx938",
                    os.fspath(source),
                    "-o",
                    os.fspath(output),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            path = cache.put(output.read_bytes(), name, binary=True)

    library = ct.CDLL(path)
    pointer = ct.POINTER(ct.c_void_p)
    signatures = {
        "handle_size": ([], ct.c_size_t),
        "allocate": ([ct.c_size_t, pointer, ct.c_void_p], ct.c_int),
        "open": ([ct.c_void_p, pointer], ct.c_int),
        "close": ([ct.c_void_p], ct.c_int),
        "free": ([ct.c_void_p], ct.c_int),
    }
    for name, (arguments, result) in signatures.items():
        fn = getattr(library, f"megamoe_ipc_{name}")
        fn.argtypes = arguments
        fn.restype = result
    return library


class HipIpcSlab:
    def __init__(self, size, device, group):
        self.device = device
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.base = ct.c_void_p()
        self._mapped = []
        self.peer_bases = []
        handle = None
        error = None
        try:
            self._library = _library()
            handle_size = self._checked("handle_size", returns_status=False)
            buffer = ct.create_string_buffer(handle_size)
            self._checked("allocate", size, ct.byref(self.base), buffer)
            handle = bytes(buffer)
        except Exception as exc:
            error = str(exc)

        if not self._agree((size, handle, error)):
            self._free()
            raise RuntimeError(
                "HIP IPC allocation or workspace size differs across ranks"
            )

        error = None
        try:
            for rank, entry in enumerate(self._last_exchange):
                if rank == self.rank:
                    self.peer_bases.append(self.base.value)
                else:
                    remote = ct.c_void_p()
                    remote_handle = ct.create_string_buffer(entry[1], handle_size)
                    self._checked("open", remote_handle, ct.byref(remote))
                    self._mapped.append(remote)
                    self.peer_bases.append(remote.value)
        except Exception as exc:
            error = str(exc)
        if not self._agree((size, handle, error)):
            self.close()
            raise RuntimeError("HIP IPC could not open all peer mappings")
        del self._last_exchange

    def _agree(self, record):
        entries = [None] * self.world_size
        dist.all_gather_object(entries, record, group=self.group)
        self._last_exchange = entries
        return all(
            size == record[0] and isinstance(handle, bytes) and not error
            for size, handle, error in entries
        )

    def _checked(self, operation, *args, returns_status=True):
        result = getattr(self._library, f"megamoe_ipc_{operation}")(*args)
        if returns_status and result:
            raise RuntimeError(f"HIP IPC {operation} failed with status {result}")
        return result

    def _free(self):
        if self.base.value is not None:
            self._checked("free", self.base)
            self.base = ct.c_void_p()

    def close(self):
        if self.base.value is None:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        for pointer in self._mapped:
            self._checked("close", pointer)
        self._mapped.clear()
        self.peer_bases.clear()
        dist.barrier(group=self.group)
        self._free()
