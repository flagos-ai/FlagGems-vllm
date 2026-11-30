define internal void @ll_wave_scatter(i32 %0, ptr addrspace(1) %1, ptr addrspace(1) %2) alwaysinline {
  %wave.full.tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %4 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %wave.local.lane = and i32 %4, 63
  %5 = and i32 %wave.local.lane, 63
  %6 = lshr i32 %wave.full.tid, 6
  %7 = icmp slt i32 %6, 16
  br i1 %7, label %8, label %18

8:                                                ; preds = %3
  %9 = shl i32 %6, 10
  %10 = shl nuw nsw i32 %5, 4
  %11 = or i32 %10, 32768
  %12 = add i32 %11, %9
  %13 = tail call i64 asm sideeffect "ds_read_b64 $0, $1 offset:8\0A\09s_waitcnt lgkmcnt(0)", "=&v,v,~{memory}"(i32 %12)
  %14 = tail call i64 asm sideeffect "ds_read_b64 $0, $1\0A\09s_waitcnt lgkmcnt(0)", "=&v,v,~{memory}"(i32 %12)
  %.not = icmp eq i64 %13, 0
  br i1 %.not, label %18, label %15

15:                                               ; preds = %8
  %16 = inttoptr i64 %13 to ptr addrspace(1)
  %17 = insertelement <1 x i64> poison, i64 %14, i64 0
  store <1 x i64> %17, ptr addrspace(1) %16, align 8
  br label %18

18:                                               ; preds = %8, %15, %3
  %19 = add i32 %6, 12
  %20 = icmp slt i32 %19, 16
  br i1 %20, label %21, label %31

21:                                               ; preds = %18
  %22 = shl i32 %19, 10
  %23 = shl nuw nsw i32 %5, 4
  %24 = or i32 %23, 32768
  %25 = add i32 %24, %22
  %26 = tail call i64 asm sideeffect "ds_read_b64 $0, $1 offset:8\0A\09s_waitcnt lgkmcnt(0)", "=&v,v,~{memory}"(i32 %25)
  %27 = tail call i64 asm sideeffect "ds_read_b64 $0, $1\0A\09s_waitcnt lgkmcnt(0)", "=&v,v,~{memory}"(i32 %25)
  %.not2 = icmp eq i64 %26, 0
  br i1 %.not2, label %31, label %28

28:                                               ; preds = %21
  %29 = inttoptr i64 %26 to ptr addrspace(1)
  %30 = insertelement <1 x i64> poison, i64 %27, i64 0
  store <1 x i64> %30, ptr addrspace(1) %29, align 8
  br label %31

31:                                               ; preds = %21, %28, %18
  ret void
}
