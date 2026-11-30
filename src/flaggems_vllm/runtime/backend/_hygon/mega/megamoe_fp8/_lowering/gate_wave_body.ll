define internal void @wave_gate_worker(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, i32 %5, i32 %6, i32 %7, i32 %8, i32 %9, i32 %10, i32 %11, ptr addrspace(1) %12, ptr addrspace(1) %13) alwaysinline convergent {
  %15 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %16 = getelementptr i8, ptr addrspace(1) %1, i64 2048
  %17 = sext i32 %6 to i64
  %18 = getelementptr i32, ptr addrspace(1) %16, i64 %17
  %19 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %20 = and i32 %19, 63
  %21 = icmp ne i32 %20, 0
  br i1 %21, label %24, label %22

22:                                               ; preds = %14
  %23 = atomicrmw add ptr addrspace(1) %18, i32 1 syncscope("agent") acq_rel, align 4
  store i32 %23, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %24

24:                                               ; preds = %22, %14
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %25 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %26 = and i32 %25, 65535
  %27 = add i32 %10, -1
  %28 = icmp eq i32 %26, %27
  br i1 %28, label %29, label %33

29:                                               ; preds = %24
  br i1 %21, label %51, label %30

30:                                               ; preds = %29
  %31 = sub nuw nsw i32 65536, %10
  %32 = atomicrmw add ptr addrspace(1) %18, i32 %31 syncscope("agent") acq_rel, align 4
  br label %51

33:                                               ; preds = %24
  br i1 %21, label %36, label %34

34:                                               ; preds = %33
  %35 = atomicrmw or ptr addrspace(1) %18, i32 0 syncscope("agent") acquire, align 4
  store i32 %35, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %36

36:                                               ; preds = %34, %33
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %.in17 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %.unshifted18 = xor i32 %.in17, %25
  %37 = icmp ult i32 %.unshifted18, 65536
  %38 = icmp sgt i32 %11, 0
  %39 = and i1 %38, %37
  br i1 %39, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %36, %44
  %40 = phi i32 [ %45, %44 ], [ 0, %36 ]
  %41 = tail call i32 asm sideeffect "s_sleep 1", "=s,s,~{memory}"(i32 %5)
  br i1 %21, label %44, label %42

42:                                               ; preds = %.lr.ph
  %43 = atomicrmw or ptr addrspace(1) %18, i32 0 syncscope("agent") acquire, align 4
  store i32 %43, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %44

44:                                               ; preds = %42, %.lr.ph
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %45 = add nuw nsw i32 %40, 1
  %.in = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %.unshifted = xor i32 %.in, %25
  %46 = icmp ult i32 %.unshifted, 65536
  %47 = icmp slt i32 %45, %11
  %48 = and i1 %47, %46
  br i1 %48, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %44, %36
  %.lcssa16 = phi i1 [ %37, %36 ], [ %46, %44 ]
  %49 = sub i32 0, %5
  %50 = select i1 %.lcssa16, i32 %49, i32 %5
  br label %51

51:                                               ; preds = %._crit_edge, %30, %29
  %52 = phi i32 [ %50, %._crit_edge ], [ %5, %30 ], [ %5, %29 ]
  %53 = icmp sgt i32 %7, -1
  %54 = icmp eq i32 %52, %5
  %55 = and i1 %53, %54
  br i1 %55, label %56, label %307

56:                                               ; preds = %51
  %57 = icmp eq i32 %15, 0
  br i1 %57, label %58, label %270

58:                                               ; preds = %56
  %59 = icmp slt i32 %20, %9
  %60 = sext i32 %8 to i64
  %61 = getelementptr i64, ptr addrspace(1) %0, i64 %60
  %62 = load <1 x i64>, ptr addrspace(1) %61, align 8
  %63 = extractelement <1 x i64> %62, i64 0
  %64 = inttoptr i64 %63 to ptr addrspace(1)
  %65 = zext i32 %20 to i64
  br i1 %59, label %66, label %._crit_edge35

66:                                               ; preds = %58
  %67 = getelementptr i64, ptr addrspace(1) %0, i64 %65
  %68 = load <1 x i64>, ptr addrspace(1) %67, align 8
  br label %._crit_edge35

._crit_edge35:                                    ; preds = %58, %66
  %69 = phi <1 x i64> [ %68, %66 ], [ zeroinitializer, %58 ]
  %70 = extractelement <1 x i64> %69, i64 0
  %71 = mul i32 %9, %7
  %72 = sext i32 %71 to i64
  %73 = getelementptr i32, ptr addrspace(1) %64, i64 %72
  %74 = getelementptr i32, ptr addrspace(1) %73, i64 %65
  br i1 %59, label %75, label %77

75:                                               ; preds = %._crit_edge35
  %76 = atomicrmw add ptr addrspace(1) %74, i32 1024 acq_rel, align 4
  br label %77

77:                                               ; preds = %75, %._crit_edge35
  %78 = zext i1 %59 to i32
  %79 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %78, i32 273, i32 15, i32 15, i1 false)
  %80 = add i32 %79, %78
  %81 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %78, i32 274, i32 15, i32 15, i1 false)
  %82 = add i32 %80, %81
  %83 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %78, i32 275, i32 15, i32 15, i1 false)
  %84 = add i32 %82, %83
  %85 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %84, i32 276, i32 15, i32 14, i1 true)
  %86 = add i32 %84, %85
  %87 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %86, i32 280, i32 15, i32 12, i1 true)
  %88 = add i32 %86, %87
  %89 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %88, i32 322, i32 10, i32 15, i1 true)
  %90 = add i32 %88, %89
  %91 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %90, i32 323, i32 12, i32 15, i1 true)
  %92 = add i32 %90, %91
  %93 = select i1 %59, i32 %92, i32 0
  %94 = icmp eq i32 %93, 0
  %95 = shl i32 %93, 2
  %96 = add i32 %95, -4
  %97 = select i1 %94, i32 252, i32 %96
  %98 = tail call i32 @llvm.amdgcn.ds.permute(i32 %97, i32 -1024)
  %99 = add nsw i64 %72, %60
  %100 = shl nsw i64 %99, 2
  %101 = add i64 %70, %100
  %102 = bitcast i64 %101 to <2 x i32>
  %103 = extractelement <2 x i32> %102, i64 0
  %104 = tail call i32 @llvm.amdgcn.ds.permute(i32 %97, i32 %103)
  %105 = insertelement <2 x i32> poison, i32 %104, i64 0
  %106 = extractelement <2 x i32> %102, i64 1
  %107 = tail call i32 @llvm.amdgcn.ds.permute(i32 %97, i32 %106)
  %108 = insertelement <2 x i32> %105, i32 %107, i64 1
  %109 = bitcast <2 x i32> %108 to i64
  %110 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %59)
  %111 = tail call  i64 @llvm.ctpop.i64(i64 %110)
  %112 = trunc i64 %111 to i32
  %113 = icmp ult i32 %20, %112
  br i1 %113, label %114, label %210

114:                                              ; preds = %77
  %115 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %104, i32 304, i32 15, i32 15, i1 false)
  %116 = insertelement <2 x i32> poison, i32 %115, i64 0
  %117 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %107, i32 304, i32 15, i32 15, i1 false)
  %118 = insertelement <2 x i32> %116, i32 %117, i64 1
  %119 = bitcast <2 x i32> %118 to i64
  %120 = add i64 %109, 4
  %121 = icmp eq i64 %120, %119
  %122 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %121)
  %123 = lshr i64 %122, 1
  %124 = and i64 %123, 6148914691236517205
  %125 = sub i64 %122, %124
  %126 = lshr i64 %125, 2
  %127 = and i64 %126, 3689348814741910323
  %128 = and i64 %125, 3689348814741910323
  %129 = add nuw nsw i64 %127, %128
  %130 = lshr i64 %129, 4
  %131 = add nuw nsw i64 %130, %129
  %132 = and i64 %131, 1085102592571150095
  %133 = mul i64 %132, 72340172838076673
  %134 = icmp ult i64 %133, 2305843009213693952
  br i1 %134, label %.preheader, label %205

.preheader:                                       ; preds = %114, %.preheader
  %135 = phi i32 [ %145, %.preheader ], [ 0, %114 ]
  %136 = tail call i32 @llvm.amdgcn.readfirstlane.i32(i32 %104)
  %137 = insertelement <2 x i32> poison, i32 %136, i64 0
  %138 = tail call i32 @llvm.amdgcn.readfirstlane.i32(i32 %107)
  %139 = insertelement <2 x i32> %137, i32 %138, i64 1
  %140 = bitcast <2 x i32> %139 to i64
  %141 = icmp eq i64 %140, %109
  %142 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %141)
  %143 = tail call  i64 @llvm.ctpop.i64(i64 %142)
  %144 = trunc i64 %143 to i32
  %145 = add i32 %135, %144
  br i1 %141, label %146, label %.preheader

146:                                              ; preds = %.preheader
  %147 = lshr i64 %142, 32
  %148 = trunc i64 %147 to i32
  %149 = trunc i64 %142 to i32
  %150 = tail call i32 @llvm.amdgcn.mbcnt.lo(i32 %149, i32 0)
  %151 = tail call i32 @llvm.amdgcn.mbcnt.hi(i32 %148, i32 %150)
  %152 = add i32 %151, %135
  %153 = sub i32 %144, %151
  %154 = icmp eq i32 %151, 0
  %155 = shl i32 %152, 2
  %156 = tail call i32 @llvm.amdgcn.ds.permute(i32 %155, i32 %104)
  %157 = insertelement <2 x i32> poison, i32 %156, i64 0
  %158 = tail call i32 @llvm.amdgcn.ds.permute(i32 %155, i32 %107)
  %159 = insertelement <2 x i32> %157, i32 %158, i64 1
  %160 = bitcast <2 x i32> %159 to i64
  %161 = tail call i32 @llvm.amdgcn.ds.permute(i32 %155, i32 %98)
  %162 = shl i32 %153, 8
  %163 = zext i1 %154 to i32
  %164 = or i32 %162, %163
  %165 = or i32 %164, %155
  %166 = tail call i32 @llvm.amdgcn.ds.permute(i32 %155, i32 %165)
  %167 = lshr i32 %166, 8
  %168 = and i32 %167, 255
  %169 = and i32 %166, 1
  %.not8 = icmp eq i32 %169, 0
  %170 = icmp ne i32 %168, 1
  %171 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %170)
  %.not9 = icmp eq i64 %171, 0
  br i1 %.not9, label %203, label %172

172:                                              ; preds = %146
  %173 = add i32 %166, 128
  %174 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %173, i32 %161)
  %175 = icmp ugt i32 %168, 32
  %176 = select i1 %175, i32 %174, i32 0
  %177 = add i32 %176, %161
  %178 = add i32 %166, 64
  %179 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %178, i32 %177)
  %180 = icmp ugt i32 %168, 16
  %181 = select i1 %180, i32 %179, i32 0
  %182 = add i32 %177, %181
  %183 = add i32 %166, 32
  %184 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %183, i32 %182)
  %185 = icmp ugt i32 %168, 8
  %186 = select i1 %185, i32 %184, i32 0
  %187 = add i32 %182, %186
  %188 = add i32 %166, 16
  %189 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %188, i32 %187)
  %190 = icmp ugt i32 %168, 4
  %191 = select i1 %190, i32 %189, i32 0
  %192 = add i32 %187, %191
  %193 = add i32 %166, 8
  %194 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %193, i32 %192)
  %195 = icmp ugt i32 %168, 2
  %196 = select i1 %195, i32 %194, i32 0
  %197 = add i32 %192, %196
  %198 = add i32 %166, 4
  %199 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %198, i32 %197)
  %200 = icmp ugt i32 %168, 1
  %201 = select i1 %200, i32 %199, i32 0
  %202 = add i32 %197, %201
  br label %203

203:                                              ; preds = %172, %146
  %204 = phi i32 [ %202, %172 ], [ %161, %146 ]
  br i1 %.not8, label %210, label %205

205:                                              ; preds = %203, %114
  %206 = phi i64 [ %160, %203 ], [ %109, %114 ]
  %207 = phi i32 [ %204, %203 ], [ %98, %114 ]
  %208 = inttoptr i64 %206 to ptr addrspace(1)
  %209 = atomicrmw add ptr addrspace(1) %208, i32 %207 acq_rel, align 4
  br label %210

210:                                              ; preds = %203, %205, %77
  br i1 %59, label %211, label %213

211:                                              ; preds = %210
  %212 = atomicrmw or ptr addrspace(1) %74, i32 0 acquire, align 4
  br label %213

213:                                              ; preds = %211, %210
  %214 = phi i32 [ %212, %211 ], [ 0, %210 ]
  %215 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %214, i32 280, i32 15, i32 15, i1 true)
  %216 = tail call i32 @llvm.smax.i32(i32 %214, i32 %215)
  %217 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %216, i32 276, i32 15, i32 15, i1 true)
  %218 = tail call i32 @llvm.smax.i32(i32 %216, i32 %217)
  %219 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %218, i32 274, i32 15, i32 15, i1 true)
  %220 = tail call i32 @llvm.smax.i32(i32 %218, i32 %219)
  %221 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %220, i32 273, i32 15, i32 15, i1 true)
  %222 = tail call i32 @llvm.smax.i32(i32 %220, i32 %221)
  %223 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 %222, i32 %222, i32 322, i32 10, i32 15, i1 true)
  %224 = tail call i32 @llvm.smax.i32(i32 %222, i32 %223)
  %225 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %224, i32 323, i32 15, i32 15, i1 true)
  %226 = tail call i32 @llvm.smax.i32(i32 %224, i32 %225)
  %227 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %226, i32 63)
  %228 = icmp sgt i32 %227, 0
  %229 = icmp sgt i32 %11, 0
  %230 = and i1 %228, %229
  br i1 %230, label %.lr.ph25, label %._crit_edge26

.lr.ph25:                                         ; preds = %213, %235
  %231 = phi i32 [ %250, %235 ], [ 0, %213 ]
  %232 = tail call i32 asm sideeffect "s_sleep 1", "=s,s,~{memory}"(i32 %5)
  br i1 %59, label %233, label %235

233:                                              ; preds = %.lr.ph25
  %234 = atomicrmw or ptr addrspace(1) %74, i32 0 acquire, align 4
  br label %235

235:                                              ; preds = %233, %.lr.ph25
  %236 = phi i32 [ %234, %233 ], [ 0, %.lr.ph25 ]
  %237 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %236, i32 280, i32 15, i32 15, i1 true)
  %238 = tail call i32 @llvm.smax.i32(i32 %236, i32 %237)
  %239 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %238, i32 276, i32 15, i32 15, i1 true)
  %240 = tail call i32 @llvm.smax.i32(i32 %238, i32 %239)
  %241 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %240, i32 274, i32 15, i32 15, i1 true)
  %242 = tail call i32 @llvm.smax.i32(i32 %240, i32 %241)
  %243 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %242, i32 273, i32 15, i32 15, i1 true)
  %244 = tail call i32 @llvm.smax.i32(i32 %242, i32 %243)
  %245 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 %244, i32 %244, i32 322, i32 10, i32 15, i1 true)
  %246 = tail call i32 @llvm.smax.i32(i32 %244, i32 %245)
  %247 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %246, i32 323, i32 15, i32 15, i1 true)
  %248 = tail call i32 @llvm.smax.i32(i32 %246, i32 %247)
  %249 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %248, i32 63)
  %250 = add nuw nsw i32 %231, 1
  %251 = icmp sgt i32 %249, 0
  %252 = icmp slt i32 %250, %11
  %253 = and i1 %251, %252
  br i1 %253, label %.lr.ph25, label %._crit_edge26

._crit_edge26:                                    ; preds = %235, %213
  %.lcssa = phi i32 [ %227, %213 ], [ %249, %235 ]
  %254 = zext i32 %7 to i64
  %255 = getelementptr i32, ptr addrspace(1) %3, i64 %254
  %256 = icmp slt i32 %.lcssa, 1
  %257 = sub i32 0, %5
  %258 = select i1 %256, i32 %5, i32 %257
  br i1 %21, label %261, label %259

259:                                              ; preds = %._crit_edge26
  %260 = atomicrmw or ptr addrspace(1) %255, i32 0 acquire, align 4
  store i32 %260, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %261

261:                                              ; preds = %259, %._crit_edge26
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %262 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %263 = tail call i32 @llvm.abs.i32(i32 %262, i1 false)
  %264 = icmp slt i32 %263, %5
  br i1 %264, label %265, label %307

265:                                              ; preds = %261
  br i1 %21, label %269, label %266

266:                                              ; preds = %265
  %267 = cmpxchg ptr addrspace(1) %255, i32 %262, i32 %258 acq_rel monotonic, align 4
  %268 = extractvalue { i32, i1 } %267, 0
  store i32 %268, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %269

269:                                              ; preds = %266, %265
  tail call void asm sideeffect "s_waitcnt lgkmcnt(0) ", ""()
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  br label %.sink.split

270:                                              ; preds = %56
  %271 = zext i32 %7 to i64
  %272 = getelementptr i32, ptr addrspace(1) %3, i64 %271
  br i1 %21, label %275, label %273

273:                                              ; preds = %270
  %274 = atomicrmw or ptr addrspace(1) %272, i32 0 acquire, align 4
  store i32 %274, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %275

275:                                              ; preds = %273, %270
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %276 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %277 = tail call i32 @llvm.abs.i32(i32 %276, i1 false)
  %278 = icmp slt i32 %277, %5
  %279 = icmp sgt i32 %11, 0
  %280 = and i1 %279, %278
  br i1 %280, label %.lr.ph20, label %._crit_edge21

.lr.ph20:                                         ; preds = %275, %284
  %281 = phi i32 [ %285, %284 ], [ 0, %275 ]
  br i1 %21, label %284, label %282

282:                                              ; preds = %.lr.ph20
  %283 = atomicrmw or ptr addrspace(1) %272, i32 0 acquire, align 4
  store i32 %283, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %284

284:                                              ; preds = %282, %.lr.ph20
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %285 = add nuw nsw i32 %281, 1
  %286 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %287 = tail call i32 @llvm.abs.i32(i32 %286, i1 false)
  %288 = icmp slt i32 %287, %5
  %289 = icmp slt i32 %285, %11
  %290 = and i1 %289, %288
  br i1 %290, label %.lr.ph20, label %._crit_edge21

._crit_edge21:                                    ; preds = %284, %275
  %.lcssa15 = phi i32 [ %276, %275 ], [ %286, %284 ]
  %.lcssa14 = phi i1 [ %278, %275 ], [ %288, %284 ]
  br i1 %.lcssa14, label %291, label %307

291:                                              ; preds = %._crit_edge21
  %292 = sub nsw i32 0, %5
  br i1 %21, label %295, label %293

293:                                              ; preds = %291
  %294 = atomicrmw or ptr addrspace(1) %272, i32 0 acquire, align 4
  store i32 %294, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %295

295:                                              ; preds = %293, %291
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  fence syncscope("workgroup") acquire
  %296 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %297 = tail call i32 @llvm.abs.i32(i32 %296, i1 false)
  %298 = icmp slt i32 %297, %5
  br i1 %298, label %299, label %307

299:                                              ; preds = %295
  br i1 %21, label %303, label %300

300:                                              ; preds = %299
  %301 = cmpxchg ptr addrspace(1) %272, i32 %296, i32 %292 acq_rel monotonic, align 4
  %302 = extractvalue { i32, i1 } %301, 0
  store i32 %302, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  br label %303

303:                                              ; preds = %300, %299
  tail call void asm sideeffect "s_waitcnt lgkmcnt(0) ", ""()
  fence syncscope("workgroup") release
  call void asm sideeffect "s_waitcnt lgkmcnt(0)", "~{memory}"()
  br label %.sink.split

.sink.split:                                      ; preds = %303, %269
  %.sink53 = phi i32 [ %262, %269 ], [ %296, %303 ]
  %.sink50 = phi i32 [ %258, %269 ], [ %292, %303 ]
  fence syncscope("workgroup") acquire
  %304 = load i32, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @global_smem, i32 51008), align 16
  %305 = icmp eq i32 %304, %.sink53
  %306 = select i1 %305, i32 %.sink50, i32 %304
  br label %307

307:                                              ; preds = %.sink.split, %261, %295, %._crit_edge21, %51
  %308 = phi i32 [ %52, %51 ], [ %262, %261 ], [ %.lcssa15, %._crit_edge21 ], [ %296, %295 ], [ %306, %.sink.split ]
  %.not10 = icmp eq i32 %308, %5
  %brmerge = or i1 %21, %.not10
  br i1 %brmerge, label %311, label %309

309:                                              ; preds = %307
  %310 = atomicrmw xchg ptr addrspace(1) %4, i32 1 release, align 4
  br label %311

311:                                              ; preds = %307, %309
  %312 = zext i1 %.not10 to i32
  %313 = tail call i32 asm sideeffect "ds_wrxchg_rtn_b32 $0, $1, $2\0A\09s_waitcnt lgkmcnt(0)", "=&v,v,v,~{memory}"(i32 51000, i32 %312)
  ret void
}
