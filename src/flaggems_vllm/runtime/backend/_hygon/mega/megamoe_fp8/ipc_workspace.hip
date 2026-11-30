// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstring>

extern "C" size_t megamoe_ipc_handle_size() {
  return sizeof(hipIpcMemHandle_t);
}

extern "C" int megamoe_ipc_allocate(size_t size, void **device_ptr,
                                     void *handle_bytes) {
  void *base = nullptr;
  // The peer protocol uses system-scope atomics on the published flags.
  // Keep the IPC slab coherent with the target's fine-grained allocation.
  hipError_t status = hipExtMallocWithFlags(&base, size, hipDeviceMallocFinegrained);
  if (status != hipSuccess)
    return status;
  status = hipMemset(base, 0, size);
  if (status == hipSuccess)
    status = hipDeviceSynchronize();
  hipIpcMemHandle_t handle{};
  if (status == hipSuccess)
    status = hipIpcGetMemHandle(&handle, base);
  if (status != hipSuccess) {
    hipFree(base);
    return status;
  }
  std::memcpy(handle_bytes, &handle, sizeof(handle));
  *device_ptr = base;
  return hipSuccess;
}

extern "C" int megamoe_ipc_open(const void *handle_bytes, void **ptr) {
  hipIpcMemHandle_t handle{};
  std::memcpy(&handle, handle_bytes, sizeof(handle));
  return hipIpcOpenMemHandle(ptr, handle, hipIpcMemLazyEnablePeerAccess);
}

extern "C" int megamoe_ipc_close(void *ptr) {
  return hipIpcCloseMemHandle(ptr);
}

extern "C" int megamoe_ipc_free(void *ptr) {
  return hipFree(ptr);
}
