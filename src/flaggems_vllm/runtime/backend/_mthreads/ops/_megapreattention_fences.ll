; Copyright 2026 FlagOS Contributors
; SPDX-License-Identifier: Apache-2.0
;
; These are the same MUSA intrinsics used by the toolkit's system-scope
; atomic_thread_fence on MP 3.1. LLVM's generic AtomicFence is not selectable
; on this backend.

declare void @llvm.musa.fence.rel()
declare void @llvm.musa.fence.acq()

define i32 @megapreattention_release_system(i32 %lane) alwaysinline nounwind {
  call void @llvm.musa.fence.rel()
  ret i32 %lane
}

define i32 @megapreattention_acquire_system(i32 %lane) alwaysinline nounwind {
  call void @llvm.musa.fence.acq()
  ret i32 %lane
}
