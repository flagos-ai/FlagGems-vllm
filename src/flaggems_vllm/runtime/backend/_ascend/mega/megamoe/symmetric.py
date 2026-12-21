# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collective preparation of peer-addressable storage for device-side MoE.

No method here participates in Graph replay. The kernel protocol, not a host
collective, owns per-invocation publication, consumption and slot reuse.
"""

import math

import torch
import torch.distributed as dist


class SymmetricArena:
    _standalone = False

    def __init__(self, *, group, rendezvous, heap_bytes, geometry):
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.device = torch.npu.current_device()
        import shmem

        self.group, self.runtime = group, shmem
        self.heap_bytes, self.used = heap_bytes, 16 << 20
        self.allocations = []
        self.closed = True
        self.owns_runtime = rendezvous is not None
        status = shmem.aclshmemx_init_status()
        expected = (
            shmem.InitStatus.NOT_INITIALIZED
            if self.owns_runtime
            else shmem.InitStatus.INITIALIZED
        )
        ready = status == expected and not SymmetricArena._standalone
        matched = self.owns_runtime or (
            ready and (shmem.my_pe(), shmem.pe_count()) == (self.rank, self.world)
        )
        # A local failure must stop every rank before the first allocation.
        states = [None] * self.world
        layout = (geometry, rendezvous)
        dist.all_gather_object(states, (layout, ready, matched), group=group)
        if any(config != layout for config, _, _ in states):
            raise ValueError("rank geometry mismatch")
        if not all(ok for _, ok, _ in states):
            raise RuntimeError("SHMEM initialization state does not match rendezvous")
        if not all(match for _, _, match in states):
            raise ValueError("SHMEM rank and size must match the EP group")
        if not self.owns_runtime:
            self.closed = False
            return
        shmem.set_conf_store_tls(False, "")
        attr = shmem.InitAttr()
        attr.my_rank, attr.n_ranks = self.rank, self.world
        attr.local_mem_size = heap_bytes
        attr.ip_port = rendezvous
        attr.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
        status = shmem.aclshmem_init(attr)
        if status != 0:
            raise RuntimeError(f"SHMEM initialization failed: {status}")
        self.closed = False
        SymmetricArena._standalone = True

    def allocate(self, shape, dtype):
        if self.closed:
            raise RuntimeError("SHMEM arena is closed")
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("positive allocation dimensions required")
        size = math.prod(shape) * dtype.itemsize
        padded = (size + 511) // 512 * 512
        if self.used + padded > self.heap_bytes:
            raise ValueError("SHMEM allocation exceeds prepared heap budget")
        local = self.runtime.aclshmem_create_tensor(
            list(shape), dtype=dtype, device_id=self.device
        )
        self.allocations.append(local)
        peers = []
        self.used += padded
        for rank in range(self.world):
            address = self.runtime.aclshmem_ptr(local.data_ptr(), rank)
            if not address:
                raise RuntimeError(f"no SHMEM mapping for peer {rank}")
            peers.append(
                self.runtime.construct_tensor_from_ptr(
                    address, list(shape), dtype, local.device
                )
            )
        return local, tuple(peers)

    def close(self):
        if self.closed:
            return
        if (
            torch.npu.is_current_stream_capturing()
            or torch.npu.current_device() != self.device
        ):
            raise RuntimeError("close the workspace on its NPU outside graph capture")
        torch.npu.synchronize()
        dist.barrier(group=self.group)
        for local in reversed(self.allocations):
            self.runtime.aclshmem_free_tensor(local)
        self.allocations.clear()
        if self.owns_runtime:
            self.runtime.aclshmem_finalize()
            SymmetricArena._standalone = False
        self.closed = True
