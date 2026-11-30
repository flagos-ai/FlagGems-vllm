define internal void @ht_wave_pull_m128(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6, ptr addrspace(1) %7, ptr addrspace(1) %8, ptr addrspace(1) %9, ptr addrspace(1) %10, ptr addrspace(1) %11, i32 %12, i32 %13, i32 %14, i32 %15, i32 %16, ptr addrspace(1) %17, ptr addrspace(1) %18) alwaysinline {
  %wave.full.tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %20 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %21 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %wave.local.lane = and i32 %21, 63
  %22 = and i32 %wave.local.lane, 63
  %23 = lshr i32 %wave.full.tid, 6
  %24 = sdiv i32 384, %13
  %25 = mul i32 %14, 6
  %26 = sext i32 %12 to i64
  %27 = getelementptr i64, ptr addrspace(1) %2, i64 %26
  %28 = load <1 x i64>, ptr addrspace(1) %27, align 8
  %29 = extractelement <1 x i64> %28, i64 0
  %30 = inttoptr i64 %29 to ptr addrspace(1)
  %31 = sext i32 %24 to i64
  %32 = getelementptr i32, ptr addrspace(1) %6, i64 %31
  %33 = load <1 x i32>, ptr addrspace(1) %32, align 4
  %34 = extractelement <1 x i32> %33, i64 0
  %35 = zext i32 %22 to i64
  %36 = getelementptr i32, ptr addrspace(1) %6, i64 %35
  %37 = icmp slt i32 %22, %24
  br i1 %37, label %38, label %41

38:                                               ; preds = %19
  %39 = getelementptr i8, ptr addrspace(1) %36, i64 4
  %40 = load <1 x i32>, ptr addrspace(1) %39, align 4
  br label %41

41:                                               ; preds = %38, %19
  %42 = phi <1 x i32> [ %40, %38 ], [ <i32 2147483647>, %19 ]
  %43 = extractelement <1 x i32> %42, i64 0
  %44 = or i32 %22, 64
  %45 = icmp slt i32 %44, %24
  br i1 %45, label %46, label %49

46:                                               ; preds = %41
  %47 = getelementptr i8, ptr addrspace(1) %36, i64 260
  %48 = load <1 x i32>, ptr addrspace(1) %47, align 4
  br label %49

49:                                               ; preds = %46, %41
  %50 = phi <1 x i32> [ %48, %46 ], [ <i32 2147483647>, %41 ]
  %51 = extractelement <1 x i32> %50, i64 0
  %52 = or i32 %22, 128
  %53 = icmp slt i32 %52, %24
  br i1 %53, label %54, label %57

54:                                               ; preds = %49
  %55 = getelementptr i8, ptr addrspace(1) %36, i64 516
  %56 = load <1 x i32>, ptr addrspace(1) %55, align 4
  br label %57

57:                                               ; preds = %54, %49
  %58 = phi <1 x i32> [ %56, %54 ], [ <i32 2147483647>, %49 ]
  %59 = extractelement <1 x i32> %58, i64 0
  %60 = getelementptr i32, ptr addrspace(1) %7, i64 %35
  br i1 %37, label %61, label %63

61:                                               ; preds = %57
  %62 = load <1 x i32>, ptr addrspace(1) %60, align 4
  br label %63

63:                                               ; preds = %61, %57
  %64 = phi <1 x i32> [ %62, %61 ], [ zeroinitializer, %57 ]
  %65 = extractelement <1 x i32> %64, i64 0
  br i1 %45, label %66, label %69

66:                                               ; preds = %63
  %67 = getelementptr i8, ptr addrspace(1) %60, i64 256
  %68 = load <1 x i32>, ptr addrspace(1) %67, align 4
  br label %69

69:                                               ; preds = %66, %63
  %70 = phi <1 x i32> [ %68, %66 ], [ zeroinitializer, %63 ]
  %71 = extractelement <1 x i32> %70, i64 0
  br i1 %53, label %72, label %75

72:                                               ; preds = %69
  %73 = getelementptr i8, ptr addrspace(1) %60, i64 512
  %74 = load <1 x i32>, ptr addrspace(1) %73, align 4
  br label %75

75:                                               ; preds = %72, %69
  %76 = phi <1 x i32> [ %74, %72 ], [ zeroinitializer, %69 ]
  %77 = extractelement <1 x i32> %76, i64 0
  %78 = icmp slt i32 %22, %13
  br i1 %78, label %79, label %82

79:                                               ; preds = %75
  %80 = getelementptr i64, ptr addrspace(1) %0, i64 %35
  %81 = load <2 x i32>, ptr addrspace(1) %80, align 8
  br label %82

82:                                               ; preds = %79, %75
  %bc3 = phi <2 x i32> [ %81, %79 ], [ zeroinitializer, %75 ]
  br i1 %78, label %83, label %86

83:                                               ; preds = %82
  %84 = getelementptr i64, ptr addrspace(1) %1, i64 %35
  %85 = load <2 x i32>, ptr addrspace(1) %84, align 8
  br label %86

86:                                               ; preds = %83, %82
  %bc4 = phi <2 x i32> [ %85, %83 ], [ zeroinitializer, %82 ]
  %87 = mul i32 %20, 12
  %88 = add i32 %23, %87
  %89 = mul i32 %15, 12
  %90 = icmp slt i32 %88, %34
  br i1 %90, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %86
  %.not = icmp eq i32 %16, 0
  %91 = shl nuw nsw i32 %22, 1
  %92 = icmp ne i32 %22, 0
  %93 = and i1 %92, %78
  %94 = add nsw i32 %22, -1
  %95 = mul nsw i32 %24, %94
  %96 = sext i32 %95 to i64
  %97 = getelementptr i32, ptr addrspace(1) %8, i64 %96
  %98 = extractelement <2 x i32> %bc3, i64 0
  %99 = extractelement <2 x i32> %bc3, i64 1
  %100 = extractelement <2 x i32> %bc4, i64 0
  %101 = extractelement <2 x i32> %bc4, i64 1
  %102 = zext i32 %91 to i64
  %brmerge = or i1 %92, %.not
  %103 = mul i32 %13, %20
  %104 = sext i32 %103 to i64
  %105 = getelementptr i32, ptr addrspace(1) %10, i64 %104
  br label %106

106:                                              ; preds = %.lr.ph, %267
  %107 = phi i32 [ %88, %.lr.ph ], [ %268, %267 ]
  %108 = phi i32 [ 0, %.lr.ph ], [ %160, %267 ]
  %109 = phi i32 [ 0, %.lr.ph ], [ %159, %267 ]
  %110 = phi i32 [ 0, %.lr.ph ], [ %158, %267 ]
  %111 = phi i32 [ 0, %.lr.ph ], [ %157, %267 ]
  %112 = phi i32 [ 0, %.lr.ph ], [ %156, %267 ]
  %.not2 = icmp slt i32 %107, %110
  br i1 %.not2, label %155, label %113

113:                                              ; preds = %106
  %114 = icmp sle i32 %43, %107
  %115 = zext i1 %114 to i32
  %116 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %115)
  %117 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %116, i32 0)
  %118 = icmp sle i32 %51, %107
  %119 = zext i1 %118 to i32
  %120 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %119)
  %121 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %120, i32 0)
  %122 = add i32 %121, %117
  %123 = icmp sle i32 %59, %107
  %124 = zext i1 %123 to i32
  %125 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %124)
  %126 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %125, i32 0)
  %127 = add i32 %122, %126
  %128 = add i32 %127, -1
  %129 = icmp slt i32 %128, 64
  %130 = icmp slt i32 %128, 128
  %131 = select i1 %130, i32 %51, i32 %59
  %132 = select i1 %129, i32 %43, i32 %131
  %133 = icmp slt i32 %127, 64
  %134 = icmp slt i32 %127, 128
  %135 = select i1 %134, i32 %51, i32 %59
  %136 = select i1 %133, i32 %43, i32 %135
  %137 = select i1 %134, i32 %71, i32 %77
  %138 = select i1 %133, i32 %65, i32 %137
  %139 = icmp sgt i32 %127, 0
  %140 = shl i32 %128, 2
  %141 = and i32 %140, 252
  %142 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %141, i32 %132)
  %143 = select i1 %139, i32 %142, i32 0
  %144 = shl i32 %127, 2
  %145 = and i32 %144, 252
  %146 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %145, i32 %136)
  %147 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %145, i32 %138)
  br i1 %93, label %148, label %152

148:                                              ; preds = %113
  %149 = sext i32 %127 to i64
  %150 = getelementptr i32, ptr addrspace(1) %97, i64 %149
  %151 = load <1 x i32>, ptr addrspace(1) %150, align 4
  br label %152

152:                                              ; preds = %148, %113
  %153 = phi <1 x i32> [ %151, %148 ], [ zeroinitializer, %113 ]
  %154 = extractelement <1 x i32> %153, i64 0
  br label %155

155:                                              ; preds = %152, %106
  %156 = phi i32 [ %127, %152 ], [ %112, %106 ]
  %157 = phi i32 [ %143, %152 ], [ %111, %106 ]
  %158 = phi i32 [ %146, %152 ], [ %110, %106 ]
  %159 = phi i32 [ %147, %152 ], [ %109, %106 ]
  %160 = phi i32 [ %154, %152 ], [ %108, %106 ]
  %161 = sub i32 %107, %157
  %162 = icmp sle i32 %160, %161
  %163 = and i1 %78, %162
  %164 = zext i1 %163 to i32
  %165 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %164)
  %166 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %165, i32 0)
  %167 = add i32 %166, -1
  %168 = shl i32 %167, 2
  %169 = and i32 %168, 252
  %170 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %169, i32 %160)
  %171 = mul i32 %156, %13
  %172 = add i32 %167, %171
  %173 = mul i32 %172, %25
  %174 = sext i32 %173 to i64
  %175 = getelementptr i32, ptr addrspace(1) %30, i64 %174
  %176 = sext i32 %161 to i64
  %177 = getelementptr i32, ptr addrspace(1) %175, i64 %176
  %178 = sub i32 0, %170
  %179 = sext i32 %178 to i64
  %180 = getelementptr i32, ptr addrspace(1) %177, i64 %179
  %181 = load <1 x i32>, ptr addrspace(1) %180, align 4
  %182 = extractelement <1 x i32> %181, i64 0
  %183 = icmp sgt i32 %182, -1
  %184 = icmp slt i32 %182, %25
  %185 = and i1 %183, %184
  %brmerge7 = or i1 %185, %92
  %.mux = select i1 %185, i32 %182, i32 0
  br i1 %brmerge7, label %188, label %186

186:                                              ; preds = %155
  %187 = atomicrmw xchg ptr addrspace(1) %11, i32 32 release, align 4
  br label %188

188:                                              ; preds = %155, %186
  %189 = phi i32 [ %.mux, %155 ], [ 0, %186 ]
  %190 = udiv i32 %189, 6
  %.frozen = freeze i32 %161
  %191 = sdiv i32 %.frozen, 128
  %192 = mul i32 %191, 128
  %.decomposed = sub i32 %.frozen, %192
  %193 = add i32 %159, %191
  %194 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %169, i32 %98)
  %195 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %169, i32 %99)
  %196 = insertelement <2 x i32> poison, i32 %194, i64 0
  %197 = insertelement <2 x i32> %196, i32 %195, i64 1
  %198 = bitcast <2 x i32> %197 to i64
  %199 = inttoptr i64 %198 to ptr addrspace(1)
  %200 = mul i32 %190, 640
  %201 = sext i32 %200 to i64
  %202 = getelementptr i64, ptr addrspace(1) %199, i64 %201
  %203 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %169, i32 %100)
  %204 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %169, i32 %101)
  %205 = insertelement <2 x i32> poison, i32 %203, i64 0
  %206 = insertelement <2 x i32> %205, i32 %204, i64 1
  %207 = bitcast <2 x i32> %206 to i64
  %208 = inttoptr i64 %207 to ptr addrspace(1)
  %209 = zext i32 %190 to i64
  %210 = getelementptr float, ptr addrspace(1) %208, i64 %209
  %211 = load <1 x float>, ptr addrspace(1) %210, align 4
  %212 = getelementptr i64, ptr addrspace(1) %202, i64 %102
  %213 = load <1 x i64>, ptr addrspace(1) %212, align 8
  %214 = getelementptr i8, ptr addrspace(1) %212, i64 8
  %215 = load <1 x i64>, ptr addrspace(1) %214, align 8
  %216 = getelementptr i8, ptr addrspace(1) %212, i64 1024
  %217 = load <1 x i64>, ptr addrspace(1) %216, align 8
  %218 = getelementptr i8, ptr addrspace(1) %212, i64 1032
  %219 = load <1 x i64>, ptr addrspace(1) %218, align 8
  %220 = getelementptr i8, ptr addrspace(1) %212, i64 2048
  %221 = load <1 x i64>, ptr addrspace(1) %220, align 8
  %222 = getelementptr i8, ptr addrspace(1) %212, i64 2056
  %223 = load <1 x i64>, ptr addrspace(1) %222, align 8
  %224 = getelementptr i8, ptr addrspace(1) %212, i64 3072
  %225 = load <1 x i64>, ptr addrspace(1) %224, align 8
  %226 = getelementptr i8, ptr addrspace(1) %212, i64 3080
  %227 = load <1 x i64>, ptr addrspace(1) %226, align 8
  %228 = getelementptr i8, ptr addrspace(1) %212, i64 4096
  %229 = load <1 x i64>, ptr addrspace(1) %228, align 8
  %230 = getelementptr i8, ptr addrspace(1) %212, i64 4104
  %231 = load <1 x i64>, ptr addrspace(1) %230, align 8
  %232 = sext i32 %193 to i64
  %233 = shl nsw i64 %232, 7
  %234 = sext i32 %.decomposed to i64
  %235 = add nsw i64 %233, %234
  %.idx = mul nsw i64 %235, 5120
  %236 = getelementptr i8, ptr addrspace(1) %3, i64 %.idx
  %237 = getelementptr i64, ptr addrspace(1) %236, i64 %102
  store <1 x i64> %213, ptr addrspace(1) %237, align 8
  %238 = getelementptr i8, ptr addrspace(1) %237, i64 8
  store <1 x i64> %215, ptr addrspace(1) %238, align 8
  %239 = getelementptr i8, ptr addrspace(1) %236, i64 1024
  %240 = getelementptr i64, ptr addrspace(1) %239, i64 %102
  store <1 x i64> %217, ptr addrspace(1) %240, align 8
  %241 = getelementptr i8, ptr addrspace(1) %240, i64 8
  store <1 x i64> %219, ptr addrspace(1) %241, align 8
  %242 = getelementptr i8, ptr addrspace(1) %236, i64 2048
  %243 = getelementptr i64, ptr addrspace(1) %242, i64 %102
  store <1 x i64> %221, ptr addrspace(1) %243, align 8
  %244 = getelementptr i8, ptr addrspace(1) %243, i64 8
  store <1 x i64> %223, ptr addrspace(1) %244, align 8
  %245 = getelementptr i8, ptr addrspace(1) %236, i64 3072
  %246 = getelementptr i64, ptr addrspace(1) %245, i64 %102
  store <1 x i64> %225, ptr addrspace(1) %246, align 8
  %247 = getelementptr i8, ptr addrspace(1) %246, i64 8
  store <1 x i64> %227, ptr addrspace(1) %247, align 8
  %248 = getelementptr i8, ptr addrspace(1) %236, i64 4096
  %249 = getelementptr i64, ptr addrspace(1) %248, i64 %102
  store <1 x i64> %229, ptr addrspace(1) %249, align 8
  %250 = getelementptr i8, ptr addrspace(1) %249, i64 8
  store <1 x i64> %231, ptr addrspace(1) %250, align 8
  br i1 %92, label %.critedge, label %251

251:                                              ; preds = %188
  %252 = sext i32 %107 to i64
  %253 = getelementptr float, ptr addrspace(1) %4, i64 %252
  store <1 x float> %211, ptr addrspace(1) %253, align 4
  %254 = getelementptr i32, ptr addrspace(1) %5, i64 %252
  %255 = mul i32 %167, %25
  %256 = add i32 %189, %255
  %257 = insertelement <1 x i32> poison, i32 %256, i64 0
  store <1 x i32> %257, ptr addrspace(1) %254, align 4
  br label %.critedge

.critedge:                                        ; preds = %188, %251
  br i1 %brmerge, label %262, label %258

258:                                              ; preds = %.critedge
  %259 = sext i32 %167 to i64
  %260 = getelementptr i32, ptr addrspace(1) %105, i64 %259
  %261 = atomicrmw add ptr addrspace(1) %260, i32 1 syncscope("agent") monotonic, align 4
  br label %262

262:                                              ; preds = %.critedge, %258
  %263 = tail call i32 asm sideeffect "s_waitcnt vmcnt(0)", "=s,s,~{memory}"(i32 %193)
  br i1 %92, label %267, label %264

264:                                              ; preds = %262
  %265 = getelementptr i32, ptr addrspace(1) %9, i64 %232
  %266 = atomicrmw add ptr addrspace(1) %265, i32 1 syncscope("agent") acq_rel, align 4
  br label %267

267:                                              ; preds = %264, %262
  %268 = add i32 %107, %89
  %269 = icmp slt i32 %268, %34
  br i1 %269, label %106, label %._crit_edge

._crit_edge:                                      ; preds = %267, %86
  ret void
}
