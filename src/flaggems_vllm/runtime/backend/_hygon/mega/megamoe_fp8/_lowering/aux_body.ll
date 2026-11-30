define internal void @ll_wave_pull(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6, ptr addrspace(1) %7, ptr addrspace(1) %8, ptr addrspace(1) %9, ptr addrspace(1) %10, ptr addrspace(1) %11, ptr addrspace(1) %12, ptr addrspace(1) %13, i32 %14, i32 %15, i32 %16, i32 %17, i32 %18, i32 %19, i32 %20, ptr addrspace(1) %21, ptr addrspace(1) %22) alwaysinline {
  %wave.full.tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %24 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  %25 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %wave.local.lane = and i32 %25, 63
  %26 = and i32 %wave.local.lane, 63
  %27 = lshr i32 %wave.full.tid, 6
  %28 = sdiv i32 384, %15
  %29 = mul i32 %16, 6
  %30 = sext i32 %14 to i64
  %31 = getelementptr i64, ptr addrspace(1) %2, i64 %30
  %32 = load <1 x i64>, ptr addrspace(1) %31, align 8
  %33 = extractelement <1 x i64> %32, i64 0
  %34 = inttoptr i64 %33 to ptr addrspace(1)
  %35 = sext i32 %28 to i64
  %36 = getelementptr i32, ptr addrspace(1) %6, i64 %35
  %37 = load <1 x i32>, ptr addrspace(1) %36, align 4
  %38 = extractelement <1 x i32> %37, i64 0
  %39 = zext i32 %26 to i64
  %40 = getelementptr i32, ptr addrspace(1) %6, i64 %39
  %41 = icmp slt i32 %26, %28
  br i1 %41, label %42, label %45

42:                                               ; preds = %23
  %43 = getelementptr i8, ptr addrspace(1) %40, i64 4
  %44 = load <1 x i32>, ptr addrspace(1) %43, align 4
  br label %45

45:                                               ; preds = %42, %23
  %46 = phi <1 x i32> [ %44, %42 ], [ <i32 2147483647>, %23 ]
  %47 = extractelement <1 x i32> %46, i64 0
  %48 = or i32 %26, 64
  %49 = icmp slt i32 %48, %28
  br i1 %49, label %50, label %53

50:                                               ; preds = %45
  %51 = getelementptr i8, ptr addrspace(1) %40, i64 260
  %52 = load <1 x i32>, ptr addrspace(1) %51, align 4
  br label %53

53:                                               ; preds = %50, %45
  %54 = phi <1 x i32> [ %52, %50 ], [ <i32 2147483647>, %45 ]
  %55 = extractelement <1 x i32> %54, i64 0
  %56 = or i32 %26, 128
  %57 = icmp slt i32 %56, %28
  br i1 %57, label %58, label %61

58:                                               ; preds = %53
  %59 = getelementptr i8, ptr addrspace(1) %40, i64 516
  %60 = load <1 x i32>, ptr addrspace(1) %59, align 4
  br label %61

61:                                               ; preds = %58, %53
  %62 = phi <1 x i32> [ %60, %58 ], [ <i32 2147483647>, %53 ]
  %63 = extractelement <1 x i32> %62, i64 0
  %64 = getelementptr i32, ptr addrspace(1) %7, i64 %39
  br i1 %41, label %65, label %67

65:                                               ; preds = %61
  %66 = load <1 x i32>, ptr addrspace(1) %64, align 4
  br label %67

67:                                               ; preds = %65, %61
  %68 = phi <1 x i32> [ %66, %65 ], [ zeroinitializer, %61 ]
  %69 = extractelement <1 x i32> %68, i64 0
  br i1 %49, label %70, label %73

70:                                               ; preds = %67
  %71 = getelementptr i8, ptr addrspace(1) %64, i64 256
  %72 = load <1 x i32>, ptr addrspace(1) %71, align 4
  br label %73

73:                                               ; preds = %70, %67
  %74 = phi <1 x i32> [ %72, %70 ], [ zeroinitializer, %67 ]
  %75 = extractelement <1 x i32> %74, i64 0
  br i1 %57, label %76, label %79

76:                                               ; preds = %73
  %77 = getelementptr i8, ptr addrspace(1) %64, i64 512
  %78 = load <1 x i32>, ptr addrspace(1) %77, align 4
  br label %79

79:                                               ; preds = %76, %73
  %80 = phi <1 x i32> [ %78, %76 ], [ zeroinitializer, %73 ]
  %81 = extractelement <1 x i32> %80, i64 0
  %82 = icmp slt i32 %26, %15
  br i1 %82, label %83, label %86

83:                                               ; preds = %79
  %84 = getelementptr i64, ptr addrspace(1) %0, i64 %39
  %85 = load <2 x i32>, ptr addrspace(1) %84, align 8
  br label %86

86:                                               ; preds = %83, %79
  %bc7 = phi <2 x i32> [ %85, %83 ], [ zeroinitializer, %79 ]
  br i1 %82, label %87, label %90

87:                                               ; preds = %86
  %88 = getelementptr i64, ptr addrspace(1) %1, i64 %39
  %89 = load <2 x i32>, ptr addrspace(1) %88, align 8
  br label %90

90:                                               ; preds = %87, %86
  %bc8 = phi <2 x i32> [ %89, %87 ], [ zeroinitializer, %86 ]
  %91 = mul i32 %24, 12
  %92 = add i32 %27, %91
  %93 = icmp sgt i32 %19, 0
  %94 = tail call i32 @llvm.smax.i32(i32 %19, i32 1)
  %95 = mul i32 %17, 12
  %96 = icmp slt i32 %92, %38
  br i1 %96, label %.lr.ph24, label %._crit_edge25

.lr.ph24:                                         ; preds = %90
  %97 = shl nuw nsw i32 %26, 1
  %98 = or i32 %97, 512
  %99 = or i32 %97, 384
  %100 = or i32 %97, 256
  %101 = or i32 %97, 128
  %102 = icmp ne i32 %26, 0
  %103 = and i1 %102, %82
  %104 = add nsw i32 %26, -1
  %105 = mul nsw i32 %28, %104
  %106 = sext i32 %105 to i64
  %107 = getelementptr i32, ptr addrspace(1) %8, i64 %106
  %108 = extractelement <2 x i32> %bc7, i64 0
  %109 = extractelement <2 x i32> %bc7, i64 1
  %110 = extractelement <2 x i32> %bc8, i64 0
  %111 = extractelement <2 x i32> %bc8, i64 1
  %112 = zext i32 %97 to i64
  %113 = zext i32 %101 to i64
  %114 = zext i32 %100 to i64
  %115 = zext i32 %99 to i64
  %116 = zext i32 %98 to i64
  %117 = icmp eq i32 %26, 0
  %118 = icmp sgt i32 %20, 0
  %119 = shl nuw nsw i32 %wave.local.lane, 5
  %120 = and i32 %119, 1920
  %121 = zext i32 %120 to i64
  %122 = shl nuw nsw i32 %wave.local.lane, 6
  %123 = and i32 %122, 64
  %124 = zext i32 %123 to i64
  %125 = lshr i32 %wave.local.lane, 1
  %126 = and i32 %125, 1
  %127 = zext i32 %126 to i64
  %128 = shl nuw nsw i32 %101, 4
  %129 = and i32 %128, 3968
  %130 = zext i32 %129 to i64
  %131 = shl nuw nsw i32 %100, 4
  %132 = and i32 %131, 6016
  %133 = zext i32 %132 to i64
  %134 = shl nuw nsw i32 %99, 4
  %135 = and i32 %134, 8064
  %136 = zext i32 %135 to i64
  %137 = shl nuw nsw i32 %98, 4
  %138 = and i32 %137, 10112
  %139 = zext i32 %138 to i64
  %.not9 = icmp eq i32 %19, 0
  %.not10 = icmp eq i32 %18, 0
  %brmerge14 = or i1 %102, %.not10
  %140 = mul i32 %15, %24
  %141 = sext i32 %140 to i64
  %142 = getelementptr i32, ptr addrspace(1) %10, i64 %141
  br label %143

143:                                              ; preds = %.lr.ph24, %.critedge2
  %144 = phi i32 [ %92, %.lr.ph24 ], [ %366, %.critedge2 ]
  %145 = phi i32 [ 0, %.lr.ph24 ], [ %197, %.critedge2 ]
  %146 = phi i32 [ 0, %.lr.ph24 ], [ %196, %.critedge2 ]
  %147 = phi i32 [ 0, %.lr.ph24 ], [ %195, %.critedge2 ]
  %148 = phi i32 [ 0, %.lr.ph24 ], [ %194, %.critedge2 ]
  %149 = phi i32 [ 0, %.lr.ph24 ], [ %193, %.critedge2 ]
  %.not = icmp slt i32 %144, %147
  br i1 %.not, label %192, label %150

150:                                              ; preds = %143
  %151 = icmp sle i32 %47, %144
  %152 = zext i1 %151 to i32
  %153 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %152)
  %154 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %153, i32 0)
  %155 = icmp sle i32 %55, %144
  %156 = zext i1 %155 to i32
  %157 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %156)
  %158 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %157, i32 0)
  %159 = add i32 %158, %154
  %160 = icmp sle i32 %63, %144
  %161 = zext i1 %160 to i32
  %162 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %161)
  %163 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %162, i32 0)
  %164 = add i32 %159, %163
  %165 = add i32 %164, -1
  %166 = icmp slt i32 %165, 64
  %167 = icmp slt i32 %165, 128
  %168 = select i1 %167, i32 %55, i32 %63
  %169 = select i1 %166, i32 %47, i32 %168
  %170 = icmp slt i32 %164, 64
  %171 = icmp slt i32 %164, 128
  %172 = select i1 %171, i32 %55, i32 %63
  %173 = select i1 %170, i32 %47, i32 %172
  %174 = select i1 %171, i32 %75, i32 %81
  %175 = select i1 %170, i32 %69, i32 %174
  %176 = icmp sgt i32 %164, 0
  %177 = shl i32 %165, 2
  %178 = and i32 %177, 252
  %179 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %178, i32 %169)
  %180 = select i1 %176, i32 %179, i32 0
  %181 = shl i32 %164, 2
  %182 = and i32 %181, 252
  %183 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %182, i32 %173)
  %184 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %182, i32 %175)
  br i1 %103, label %185, label %189

185:                                              ; preds = %150
  %186 = sext i32 %164 to i64
  %187 = getelementptr i32, ptr addrspace(1) %107, i64 %186
  %188 = load <1 x i32>, ptr addrspace(1) %187, align 4
  br label %189

189:                                              ; preds = %185, %150
  %190 = phi <1 x i32> [ %188, %185 ], [ zeroinitializer, %150 ]
  %191 = extractelement <1 x i32> %190, i64 0
  br label %192

192:                                              ; preds = %189, %143
  %193 = phi i32 [ %164, %189 ], [ %149, %143 ]
  %194 = phi i32 [ %180, %189 ], [ %148, %143 ]
  %195 = phi i32 [ %183, %189 ], [ %147, %143 ]
  %196 = phi i32 [ %184, %189 ], [ %146, %143 ]
  %197 = phi i32 [ %191, %189 ], [ %145, %143 ]
  %198 = sub i32 %144, %194
  %199 = icmp sle i32 %197, %198
  %200 = and i1 %82, %199
  %201 = zext i1 %200 to i32
  %202 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %201)
  %203 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %202, i32 0)
  %204 = add i32 %203, -1
  %205 = shl i32 %204, 2
  %206 = and i32 %205, 252
  %207 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %206, i32 %197)
  %208 = mul i32 %193, %15
  %209 = add i32 %204, %208
  %210 = mul i32 %209, %29
  %211 = sext i32 %210 to i64
  %212 = getelementptr i32, ptr addrspace(1) %34, i64 %211
  %213 = sext i32 %198 to i64
  %214 = getelementptr i32, ptr addrspace(1) %212, i64 %213
  %215 = sub i32 0, %207
  %216 = sext i32 %215 to i64
  %217 = getelementptr i32, ptr addrspace(1) %214, i64 %216
  %218 = load <1 x i32>, ptr addrspace(1) %217, align 4
  %219 = extractelement <1 x i32> %218, i64 0
  %220 = icmp sgt i32 %219, -1
  %221 = icmp slt i32 %219, %29
  %222 = and i1 %220, %221
  %brmerge = or i1 %222, %102
  %.mux = select i1 %222, i32 %219, i32 0
  br i1 %brmerge, label %225, label %223

223:                                              ; preds = %192
  %224 = atomicrmw xchg ptr addrspace(1) %11, i32 32 release, align 4
  br label %225

225:                                              ; preds = %192, %223
  %226 = phi i32 [ %.mux, %192 ], [ 0, %223 ]
  %227 = udiv i32 %226, 6
  %.frozen = freeze i32 %198
  %228 = sdiv i32 %.frozen, 16
  %229 = mul i32 %228, 16
  %.decomposed = sub i32 %.frozen, %229
  %230 = add i32 %196, %228
  %231 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %206, i32 %108)
  %232 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %206, i32 %109)
  %233 = insertelement <2 x i32> poison, i32 %231, i64 0
  %234 = insertelement <2 x i32> %233, i32 %232, i64 1
  %235 = bitcast <2 x i32> %234 to i64
  %236 = inttoptr i64 %235 to ptr addrspace(1)
  %237 = mul i32 %227, 640
  %238 = sext i32 %237 to i64
  %239 = getelementptr i64, ptr addrspace(1) %236, i64 %238
  %240 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %206, i32 %110)
  %241 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %206, i32 %111)
  %242 = insertelement <2 x i32> poison, i32 %240, i64 0
  %243 = insertelement <2 x i32> %242, i32 %241, i64 1
  %244 = bitcast <2 x i32> %243 to i64
  %245 = inttoptr i64 %244 to ptr addrspace(1)
  %246 = zext i32 %227 to i64
  %247 = getelementptr float, ptr addrspace(1) %245, i64 %246
  %248 = load <1 x float>, ptr addrspace(1) %247, align 4
  %249 = getelementptr i64, ptr addrspace(1) %239, i64 %112
  %250 = load <1 x i64>, ptr addrspace(1) %249, align 8
  %251 = getelementptr i8, ptr addrspace(1) %249, i64 8
  %252 = load <1 x i64>, ptr addrspace(1) %251, align 8
  %253 = getelementptr i64, ptr addrspace(1) %239, i64 %113
  %254 = load <1 x i64>, ptr addrspace(1) %253, align 8
  %255 = getelementptr i8, ptr addrspace(1) %253, i64 8
  %256 = load <1 x i64>, ptr addrspace(1) %255, align 8
  %257 = getelementptr i64, ptr addrspace(1) %239, i64 %114
  %258 = load <1 x i64>, ptr addrspace(1) %257, align 8
  %259 = getelementptr i8, ptr addrspace(1) %257, i64 8
  %260 = load <1 x i64>, ptr addrspace(1) %259, align 8
  %261 = getelementptr i64, ptr addrspace(1) %239, i64 %115
  %262 = load <1 x i64>, ptr addrspace(1) %261, align 8
  %263 = getelementptr i8, ptr addrspace(1) %261, i64 8
  %264 = load <1 x i64>, ptr addrspace(1) %263, align 8
  %265 = getelementptr i64, ptr addrspace(1) %239, i64 %116
  %266 = load <1 x i64>, ptr addrspace(1) %265, align 8
  %267 = getelementptr i8, ptr addrspace(1) %265, i64 8
  %268 = load <1 x i64>, ptr addrspace(1) %267, align 8
  %.frozen44 = freeze i32 %230
  %.frozen45 = freeze i32 %94
  %269 = sdiv i32 %.frozen44, %.frozen45
  %270 = mul i32 %269, %.frozen45
  %.decomposed46 = sub i32 %.frozen44, %270
  %271 = select i1 %93, i32 %.decomposed46, i32 %230
  %272 = select i1 %93, i32 %269, i32 0
  %273 = icmp sgt i32 %272, 0
  br i1 %273, label %274, label %297

274:                                              ; preds = %225
  %275 = sext i32 %271 to i64
  %276 = getelementptr i32, ptr addrspace(1) %13, i64 %275
  br i1 %117, label %277, label %279

277:                                              ; preds = %274
  %278 = atomicrmw or ptr addrspace(1) %276, i32 0 syncscope("agent") acquire, align 4
  br label %279

279:                                              ; preds = %277, %274
  %280 = phi i32 [ %278, %277 ], [ undef, %274 ]
  %281 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %280, i32 0)
  %282 = icmp slt i32 %281, %272
  %283 = and i1 %282, %118
  br i1 %283, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %279, %287
  %284 = phi i32 [ %290, %287 ], [ 0, %279 ]
  br i1 %117, label %285, label %287

285:                                              ; preds = %.lr.ph
  %286 = atomicrmw or ptr addrspace(1) %276, i32 0 syncscope("agent") acquire, align 4
  br label %287

287:                                              ; preds = %285, %.lr.ph
  %288 = phi i32 [ %286, %285 ], [ undef, %.lr.ph ]
  %289 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %288, i32 0)
  %290 = add nuw nsw i32 %284, 1
  %291 = icmp slt i32 %289, %272
  %292 = icmp slt i32 %290, %20
  %293 = and i1 %291, %292
  br i1 %293, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %287, %279
  %.lcssa21 = phi i32 [ %281, %279 ], [ %289, %287 ]
  %.lcssa = phi i1 [ %282, %279 ], [ %291, %287 ]
  %294 = icmp sge i32 %.lcssa21, %272
  %brmerge.not = and i1 %117, %.lcssa
  br i1 %brmerge.not, label %295, label %297

295:                                              ; preds = %._crit_edge
  %296 = atomicrmw xchg ptr addrspace(1) %11, i32 39 release, align 4
  br label %297

297:                                              ; preds = %._crit_edge, %295, %225
  %298 = phi i1 [ %294, %._crit_edge ], [ true, %225 ], [ false, %295 ]
  br i1 %298, label %299, label %.critedge2

299:                                              ; preds = %297
  %300 = sext i32 %271 to i64
  %301 = shl nsw i32 %.decomposed, 1
  %302 = sext i32 %301 to i64
  %.idx = mul nsw i64 %300, 81920
  %303 = getelementptr i8, ptr addrspace(1) %3, i64 %.idx
  %304 = getelementptr i64, ptr addrspace(1) %303, i64 %302
  %305 = getelementptr i64, ptr addrspace(1) %304, i64 %121
  %306 = getelementptr i64, ptr addrspace(1) %305, i64 %124
  %307 = getelementptr i64, ptr addrspace(1) %306, i64 %127
  store <1 x i64> %250, ptr addrspace(1) %307, align 8
  %308 = getelementptr i8, ptr addrspace(1) %307, i64 256
  store <1 x i64> %252, ptr addrspace(1) %308, align 8
  %309 = getelementptr i64, ptr addrspace(1) %304, i64 %130
  %310 = getelementptr i64, ptr addrspace(1) %309, i64 %124
  %311 = getelementptr i64, ptr addrspace(1) %310, i64 %127
  store <1 x i64> %254, ptr addrspace(1) %311, align 8
  %312 = getelementptr i8, ptr addrspace(1) %311, i64 256
  store <1 x i64> %256, ptr addrspace(1) %312, align 8
  %313 = getelementptr i64, ptr addrspace(1) %304, i64 %133
  %314 = getelementptr i64, ptr addrspace(1) %313, i64 %124
  %315 = getelementptr i64, ptr addrspace(1) %314, i64 %127
  store <1 x i64> %258, ptr addrspace(1) %315, align 8
  %316 = getelementptr i8, ptr addrspace(1) %315, i64 256
  store <1 x i64> %260, ptr addrspace(1) %316, align 8
  %317 = getelementptr i64, ptr addrspace(1) %304, i64 %136
  %318 = getelementptr i64, ptr addrspace(1) %317, i64 %124
  %319 = getelementptr i64, ptr addrspace(1) %318, i64 %127
  store <1 x i64> %262, ptr addrspace(1) %319, align 8
  %320 = getelementptr i8, ptr addrspace(1) %319, i64 256
  store <1 x i64> %264, ptr addrspace(1) %320, align 8
  %321 = getelementptr i64, ptr addrspace(1) %304, i64 %139
  %322 = getelementptr i64, ptr addrspace(1) %321, i64 %124
  %323 = getelementptr i64, ptr addrspace(1) %322, i64 %127
  store <1 x i64> %266, ptr addrspace(1) %323, align 8
  %324 = getelementptr i8, ptr addrspace(1) %323, i64 256
  store <1 x i64> %268, ptr addrspace(1) %324, align 8
  br i1 %102, label %.critedge, label %325

325:                                              ; preds = %299
  %326 = shl i32 %271, 4
  %327 = add i32 %326, %.decomposed
  %328 = select i1 %.not9, i32 %144, i32 %327
  %329 = sext i32 %328 to i64
  %330 = getelementptr float, ptr addrspace(1) %4, i64 %329
  store <1 x float> %248, ptr addrspace(1) %330, align 4
  %331 = sext i32 %144 to i64
  %332 = getelementptr i32, ptr addrspace(1) %5, i64 %331
  %333 = mul i32 %204, %29
  %334 = add i32 %226, %333
  %335 = insertelement <1 x i32> poison, i32 %334, i64 0
  store <1 x i32> %335, ptr addrspace(1) %332, align 4
  br label %.critedge

.critedge:                                        ; preds = %299, %325
  br i1 %brmerge14, label %340, label %336

336:                                              ; preds = %.critedge
  %337 = sext i32 %204 to i64
  %338 = getelementptr i32, ptr addrspace(1) %142, i64 %337
  %339 = atomicrmw add ptr addrspace(1) %338, i32 1 syncscope("agent") monotonic, align 4
  br label %340

340:                                              ; preds = %.critedge, %336
  %341 = tail call i32 asm sideeffect "s_waitcnt vmcnt(0)", "=s,s,~{memory}"(i32 %230)
  br i1 %.not9, label %342, label %347

342:                                              ; preds = %340
  br i1 %102, label %.critedge2, label %343

343:                                              ; preds = %342
  %344 = sext i32 %230 to i64
  %345 = getelementptr i32, ptr addrspace(1) %9, i64 %344
  %346 = atomicrmw add ptr addrspace(1) %345, i32 1 syncscope("agent") release, align 4
  br label %.critedge2

347:                                              ; preds = %340
  %348 = getelementptr i32, ptr addrspace(1) %9, i64 %300
  br i1 %102, label %351, label %349

349:                                              ; preds = %347
  %350 = atomicrmw add ptr addrspace(1) %348, i32 1 syncscope("agent") release, align 4
  br label %351

351:                                              ; preds = %349, %347
  %352 = phi i32 [ %350, %349 ], [ undef, %347 ]
  %353 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %352, i32 0)
  %354 = shl nsw i32 %228, 4
  %355 = add i32 %194, %354
  %356 = sub i32 %195, %355
  %357 = tail call i32 @llvm.smin.i32(i32 %356, i32 16)
  %358 = add i32 %353, 1
  %359 = icmp ne i32 %358, %357
  %brmerge17 = or i1 %102, %359
  br i1 %brmerge17, label %.critedge2, label %360

360:                                              ; preds = %351
  %361 = add i32 %272, 1
  %362 = getelementptr i32, ptr addrspace(1) %12, i64 %300
  %363 = atomicrmw or ptr addrspace(1) %348, i32 0 syncscope("agent") acquire, align 4
  %364 = atomicrmw xchg ptr addrspace(1) %362, i32 %361 syncscope("agent") release, align 4
  br label %.critedge2

.critedge2:                                       ; preds = %351, %343, %342, %360, %297
  %365 = add i32 %144, %95
  %366 = select i1 %298, i32 %365, i32 %38
  %367 = icmp slt i32 %366, %38
  br i1 %367, label %143, label %._crit_edge25

._crit_edge25:                                    ; preds = %.critedge2, %90
  ret void
}
