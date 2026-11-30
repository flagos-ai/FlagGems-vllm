define internal void @ht_wave_pull_m128ring(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6, ptr addrspace(1) %7, ptr addrspace(1) %8, ptr addrspace(1) %9, ptr addrspace(1) %10, ptr addrspace(1) %11, ptr addrspace(1) %12, ptr addrspace(1) %13, i32 %14, i32 %15, i32 %16, i32 %17, i32 %18, i32 %19, i32 %20, ptr addrspace(1) %21, ptr addrspace(1) %22) alwaysinline {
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
  %bc8 = phi <2 x i32> [ %85, %83 ], [ zeroinitializer, %79 ]
  br i1 %82, label %87, label %90

87:                                               ; preds = %86
  %88 = getelementptr i64, ptr addrspace(1) %1, i64 %39
  %89 = load <2 x i32>, ptr addrspace(1) %88, align 8
  br label %90

90:                                               ; preds = %87, %86
  %bc9 = phi <2 x i32> [ %89, %87 ], [ zeroinitializer, %86 ]
  %91 = mul i32 %24, 12
  %92 = add i32 %27, %91
  %93 = icmp sgt i32 %19, 0
  %94 = mul i32 %17, 12
  %95 = icmp slt i32 %92, %38
  br i1 %95, label %.lr.ph24, label %._crit_edge25

.lr.ph24:                                         ; preds = %90
  %96 = shl nuw nsw i32 %26, 1
  %97 = or i32 %96, 512
  %98 = or i32 %96, 384
  %99 = or i32 %96, 256
  %100 = or i32 %96, 128
  %101 = icmp ne i32 %26, 0
  %102 = and i1 %101, %82
  %103 = add nsw i32 %26, -1
  %104 = mul nsw i32 %28, %103
  %105 = sext i32 %104 to i64
  %106 = getelementptr i32, ptr addrspace(1) %8, i64 %105
  %107 = extractelement <2 x i32> %bc8, i64 0
  %108 = extractelement <2 x i32> %bc8, i64 1
  %109 = extractelement <2 x i32> %bc9, i64 0
  %110 = extractelement <2 x i32> %bc9, i64 1
  %111 = zext i32 %96 to i64
  %112 = zext i32 %100 to i64
  %113 = zext i32 %99 to i64
  %114 = zext i32 %98 to i64
  %115 = zext i32 %97 to i64
  %116 = icmp eq i32 %26, 0
  %117 = icmp sgt i32 %20, 0
  %118 = shl nuw nsw i32 %wave.local.lane, 8
  %119 = and i32 %118, 15360
  %120 = zext i32 %119 to i64
  %121 = shl nuw nsw i32 %wave.local.lane, 6
  %122 = and i32 %121, 64
  %123 = zext i32 %122 to i64
  %124 = lshr i32 %wave.local.lane, 1
  %125 = and i32 %124, 1
  %126 = zext i32 %125 to i64
  %127 = shl nuw nsw i32 %100, 7
  %128 = and i32 %127, 31744
  %129 = zext i32 %128 to i64
  %130 = shl nuw nsw i32 %99, 7
  %131 = and i32 %130, 48128
  %132 = zext i32 %131 to i64
  %133 = shl nuw nsw i32 %98, 7
  %134 = and i32 %133, 64512
  %135 = zext i32 %134 to i64
  %136 = shl nuw nsw i32 %97, 7
  %137 = and i32 %136, 80896
  %138 = zext i32 %137 to i64
  %.not10 = icmp eq i32 %18, 0
  %brmerge14 = or i1 %101, %.not10
  %139 = mul i32 %15, %24
  %140 = sext i32 %139 to i64
  %141 = getelementptr i32, ptr addrspace(1) %10, i64 %140
  br label %142

142:                                              ; preds = %.lr.ph24, %.critedge2
  %143 = phi i32 [ %92, %.lr.ph24 ], [ %366, %.critedge2 ]
  %144 = phi i32 [ 0, %.lr.ph24 ], [ %196, %.critedge2 ]
  %145 = phi i32 [ 0, %.lr.ph24 ], [ %195, %.critedge2 ]
  %146 = phi i32 [ 0, %.lr.ph24 ], [ %194, %.critedge2 ]
  %147 = phi i32 [ 0, %.lr.ph24 ], [ %193, %.critedge2 ]
  %148 = phi i32 [ 0, %.lr.ph24 ], [ %192, %.critedge2 ]
  %.not = icmp slt i32 %143, %146
  br i1 %.not, label %191, label %149

149:                                              ; preds = %142
  %150 = icmp sle i32 %47, %143
  %151 = zext i1 %150 to i32
  %152 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %151)
  %153 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %152, i32 0)
  %154 = icmp sle i32 %55, %143
  %155 = zext i1 %154 to i32
  %156 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %155)
  %157 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %156, i32 0)
  %158 = add i32 %157, %153
  %159 = icmp sle i32 %63, %143
  %160 = zext i1 %159 to i32
  %161 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %160)
  %162 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %161, i32 0)
  %163 = add i32 %158, %162
  %164 = add i32 %163, -1
  %165 = icmp slt i32 %164, 64
  %166 = icmp slt i32 %164, 128
  %167 = select i1 %166, i32 %55, i32 %63
  %168 = select i1 %165, i32 %47, i32 %167
  %169 = icmp slt i32 %163, 64
  %170 = icmp slt i32 %163, 128
  %171 = select i1 %170, i32 %55, i32 %63
  %172 = select i1 %169, i32 %47, i32 %171
  %173 = select i1 %170, i32 %75, i32 %81
  %174 = select i1 %169, i32 %69, i32 %173
  %175 = icmp sgt i32 %163, 0
  %176 = shl i32 %164, 2
  %177 = and i32 %176, 252
  %178 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %177, i32 %168)
  %179 = select i1 %175, i32 %178, i32 0
  %180 = shl i32 %163, 2
  %181 = and i32 %180, 252
  %182 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %181, i32 %172)
  %183 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %181, i32 %174)
  br i1 %102, label %184, label %188

184:                                              ; preds = %149
  %185 = sext i32 %163 to i64
  %186 = getelementptr i32, ptr addrspace(1) %106, i64 %185
  %187 = load <1 x i32>, ptr addrspace(1) %186, align 4
  br label %188

188:                                              ; preds = %184, %149
  %189 = phi <1 x i32> [ %187, %184 ], [ zeroinitializer, %149 ]
  %190 = extractelement <1 x i32> %189, i64 0
  br label %191

191:                                              ; preds = %188, %142
  %192 = phi i32 [ %163, %188 ], [ %148, %142 ]
  %193 = phi i32 [ %179, %188 ], [ %147, %142 ]
  %194 = phi i32 [ %182, %188 ], [ %146, %142 ]
  %195 = phi i32 [ %183, %188 ], [ %145, %142 ]
  %196 = phi i32 [ %190, %188 ], [ %144, %142 ]
  %197 = sub i32 %143, %193
  %198 = icmp sle i32 %196, %197
  %199 = and i1 %82, %198
  %200 = zext i1 %199 to i32
  %201 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %200)
  %202 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %201, i32 0)
  %203 = add i32 %202, -1
  %204 = shl i32 %203, 2
  %205 = and i32 %204, 252
  %206 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %205, i32 %196)
  %207 = mul i32 %192, %15
  %208 = add i32 %203, %207
  %209 = mul i32 %208, %29
  %210 = sext i32 %209 to i64
  %211 = getelementptr i32, ptr addrspace(1) %34, i64 %210
  %212 = sext i32 %197 to i64
  %213 = getelementptr i32, ptr addrspace(1) %211, i64 %212
  %214 = sub i32 0, %206
  %215 = sext i32 %214 to i64
  %216 = getelementptr i32, ptr addrspace(1) %213, i64 %215
  %217 = load <1 x i32>, ptr addrspace(1) %216, align 4
  %218 = extractelement <1 x i32> %217, i64 0
  %219 = icmp sgt i32 %218, -1
  %220 = icmp slt i32 %218, %29
  %221 = and i1 %219, %220
  %brmerge = or i1 %221, %101
  %.mux = select i1 %221, i32 %218, i32 0
  br i1 %brmerge, label %224, label %222

222:                                              ; preds = %191
  %223 = atomicrmw xchg ptr addrspace(1) %11, i32 32 release, align 4
  br label %224

224:                                              ; preds = %191, %222
  %225 = phi i32 [ %.mux, %191 ], [ 0, %222 ]
  %226 = udiv i32 %225, 6
  %.frozen = freeze i32 %197
  %227 = sdiv i32 %.frozen, 128
  %228 = mul i32 %227, 128
  %.decomposed = sub i32 %.frozen, %228
  %229 = add i32 %195, %227
  %230 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %205, i32 %107)
  %231 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %205, i32 %108)
  %232 = insertelement <2 x i32> poison, i32 %230, i64 0
  %233 = insertelement <2 x i32> %232, i32 %231, i64 1
  %234 = bitcast <2 x i32> %233 to i64
  %235 = inttoptr i64 %234 to ptr addrspace(1)
  %236 = mul i32 %226, 640
  %237 = sext i32 %236 to i64
  %238 = getelementptr i64, ptr addrspace(1) %235, i64 %237
  %239 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %205, i32 %109)
  %240 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %205, i32 %110)
  %241 = insertelement <2 x i32> poison, i32 %239, i64 0
  %242 = insertelement <2 x i32> %241, i32 %240, i64 1
  %243 = bitcast <2 x i32> %242 to i64
  %244 = inttoptr i64 %243 to ptr addrspace(1)
  %245 = zext i32 %226 to i64
  %246 = getelementptr float, ptr addrspace(1) %244, i64 %245
  %247 = load <1 x float>, ptr addrspace(1) %246, align 4
  %248 = getelementptr i64, ptr addrspace(1) %238, i64 %111
  %249 = load <1 x i64>, ptr addrspace(1) %248, align 8, !nontemporal !{i32 1}
  %250 = getelementptr i8, ptr addrspace(1) %248, i64 8
  %251 = load <1 x i64>, ptr addrspace(1) %250, align 8, !nontemporal !{i32 1}
  %252 = getelementptr i64, ptr addrspace(1) %238, i64 %112
  %253 = load <1 x i64>, ptr addrspace(1) %252, align 8, !nontemporal !{i32 1}
  %254 = getelementptr i8, ptr addrspace(1) %252, i64 8
  %255 = load <1 x i64>, ptr addrspace(1) %254, align 8, !nontemporal !{i32 1}
  %256 = getelementptr i64, ptr addrspace(1) %238, i64 %113
  %257 = load <1 x i64>, ptr addrspace(1) %256, align 8, !nontemporal !{i32 1}
  %258 = getelementptr i8, ptr addrspace(1) %256, i64 8
  %259 = load <1 x i64>, ptr addrspace(1) %258, align 8, !nontemporal !{i32 1}
  %260 = getelementptr i64, ptr addrspace(1) %238, i64 %114
  %261 = load <1 x i64>, ptr addrspace(1) %260, align 8, !nontemporal !{i32 1}
  %262 = getelementptr i8, ptr addrspace(1) %260, i64 8
  %263 = load <1 x i64>, ptr addrspace(1) %262, align 8, !nontemporal !{i32 1}
  %264 = getelementptr i64, ptr addrspace(1) %238, i64 %115
  %265 = load <1 x i64>, ptr addrspace(1) %264, align 8, !nontemporal !{i32 1}
  %266 = getelementptr i8, ptr addrspace(1) %264, i64 8
  %267 = load <1 x i64>, ptr addrspace(1) %266, align 8, !nontemporal !{i32 1}
  br i1 %93, label %268, label %271

268:                                              ; preds = %224
  %.frozen45 = freeze i32 %229
  %.frozen46 = freeze i32 %19
  %269 = sdiv i32 %.frozen45, %.frozen46
  %270 = mul i32 %269, %.frozen46
  %.decomposed47 = sub i32 %.frozen45, %270
  br label %271

271:                                              ; preds = %268, %224
  %272 = phi i32 [ %.decomposed47, %268 ], [ %229, %224 ]
  %273 = phi i32 [ %269, %268 ], [ 0, %224 ]
  %274 = icmp sgt i32 %273, 0
  br i1 %274, label %275, label %298

275:                                              ; preds = %271
  %276 = sext i32 %272 to i64
  %277 = getelementptr i32, ptr addrspace(1) %13, i64 %276
  br i1 %116, label %278, label %280

278:                                              ; preds = %275
  %279 = atomicrmw or ptr addrspace(1) %277, i32 0 syncscope("agent") acquire, align 4
  br label %280

280:                                              ; preds = %278, %275
  %281 = phi i32 [ %279, %278 ], [ undef, %275 ]
  %282 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %281, i32 0)
  %283 = icmp slt i32 %282, %273
  %284 = and i1 %283, %117
  br i1 %284, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %280, %288
  %285 = phi i32 [ %291, %288 ], [ 0, %280 ]
  br i1 %116, label %286, label %288

286:                                              ; preds = %.lr.ph
  %287 = atomicrmw or ptr addrspace(1) %277, i32 0 syncscope("agent") acquire, align 4
  br label %288

288:                                              ; preds = %286, %.lr.ph
  %289 = phi i32 [ %287, %286 ], [ undef, %.lr.ph ]
  %290 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %289, i32 0)
  %291 = add nuw nsw i32 %285, 1
  %292 = icmp slt i32 %290, %273
  %293 = icmp slt i32 %291, %20
  %294 = and i1 %292, %293
  br i1 %294, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %288, %280
  %.lcssa21 = phi i32 [ %282, %280 ], [ %290, %288 ]
  %.lcssa = phi i1 [ %283, %280 ], [ %292, %288 ]
  %295 = icmp sge i32 %.lcssa21, %273
  %brmerge.not = and i1 %116, %.lcssa
  br i1 %brmerge.not, label %296, label %298

296:                                              ; preds = %._crit_edge
  %297 = atomicrmw xchg ptr addrspace(1) %11, i32 39 release, align 4
  br label %298

298:                                              ; preds = %._crit_edge, %296, %271
  %299 = phi i1 [ %295, %._crit_edge ], [ true, %271 ], [ false, %296 ]
  br i1 %299, label %300, label %.critedge2

300:                                              ; preds = %298
  %301 = sext i32 %272 to i64
  %302 = sdiv i32 %.decomposed, 16
  %303 = shl nsw i32 %302, 7
  %304 = sext i32 %303 to i64
  %305 = mul i32 %302, 16
  %.decomposed48 = sub i32 %.decomposed, %305
  %306 = shl nsw i32 %.decomposed48, 1
  %307 = sext i32 %306 to i64
  %.idx = mul nsw i64 %301, 655360
  %308 = getelementptr i8, ptr addrspace(1) %3, i64 %.idx
  %309 = getelementptr i64, ptr addrspace(1) %308, i64 %304
  %310 = getelementptr i64, ptr addrspace(1) %309, i64 %307
  %311 = getelementptr i64, ptr addrspace(1) %310, i64 %120
  %312 = getelementptr i64, ptr addrspace(1) %311, i64 %123
  %313 = getelementptr i64, ptr addrspace(1) %312, i64 %126
  store <1 x i64> %249, ptr addrspace(1) %313, align 8, !nontemporal !{i32 1}
  %314 = getelementptr i8, ptr addrspace(1) %313, i64 256
  store <1 x i64> %251, ptr addrspace(1) %314, align 8, !nontemporal !{i32 1}
  %315 = getelementptr i64, ptr addrspace(1) %310, i64 %129
  %316 = getelementptr i64, ptr addrspace(1) %315, i64 %123
  %317 = getelementptr i64, ptr addrspace(1) %316, i64 %126
  store <1 x i64> %253, ptr addrspace(1) %317, align 8, !nontemporal !{i32 1}
  %318 = getelementptr i8, ptr addrspace(1) %317, i64 256
  store <1 x i64> %255, ptr addrspace(1) %318, align 8, !nontemporal !{i32 1}
  %319 = getelementptr i64, ptr addrspace(1) %310, i64 %132
  %320 = getelementptr i64, ptr addrspace(1) %319, i64 %123
  %321 = getelementptr i64, ptr addrspace(1) %320, i64 %126
  store <1 x i64> %257, ptr addrspace(1) %321, align 8, !nontemporal !{i32 1}
  %322 = getelementptr i8, ptr addrspace(1) %321, i64 256
  store <1 x i64> %259, ptr addrspace(1) %322, align 8, !nontemporal !{i32 1}
  %323 = getelementptr i64, ptr addrspace(1) %310, i64 %135
  %324 = getelementptr i64, ptr addrspace(1) %323, i64 %123
  %325 = getelementptr i64, ptr addrspace(1) %324, i64 %126
  store <1 x i64> %261, ptr addrspace(1) %325, align 8, !nontemporal !{i32 1}
  %326 = getelementptr i8, ptr addrspace(1) %325, i64 256
  store <1 x i64> %263, ptr addrspace(1) %326, align 8, !nontemporal !{i32 1}
  %327 = getelementptr i64, ptr addrspace(1) %310, i64 %138
  %328 = getelementptr i64, ptr addrspace(1) %327, i64 %123
  %329 = getelementptr i64, ptr addrspace(1) %328, i64 %126
  store <1 x i64> %265, ptr addrspace(1) %329, align 8, !nontemporal !{i32 1}
  %330 = getelementptr i8, ptr addrspace(1) %329, i64 256
  store <1 x i64> %267, ptr addrspace(1) %330, align 8, !nontemporal !{i32 1}
  br i1 %101, label %.critedge, label %331

331:                                              ; preds = %300
  %332 = shl i32 %272, 7
  %333 = sext i32 %332 to i64
  %334 = getelementptr float, ptr addrspace(1) %4, i64 %333
  %335 = sext i32 %.decomposed to i64
  %336 = getelementptr float, ptr addrspace(1) %334, i64 %335
  store <1 x float> %247, ptr addrspace(1) %336, align 4
  %337 = sext i32 %143 to i64
  %338 = getelementptr i32, ptr addrspace(1) %5, i64 %337
  %339 = mul i32 %203, %29
  %340 = add i32 %225, %339
  %341 = insertelement <1 x i32> poison, i32 %340, i64 0
  store <1 x i32> %341, ptr addrspace(1) %338, align 4
  br label %.critedge

.critedge:                                        ; preds = %300, %331
  br i1 %brmerge14, label %346, label %342

342:                                              ; preds = %.critedge
  %343 = sext i32 %203 to i64
  %344 = getelementptr i32, ptr addrspace(1) %141, i64 %343
  %345 = atomicrmw add ptr addrspace(1) %344, i32 1 syncscope("agent") monotonic, align 4
  br label %346

346:                                              ; preds = %.critedge, %342
  %347 = tail call i32 asm sideeffect "s_waitcnt vmcnt(0)", "=s,s,~{memory}"(i32 %229)
  %348 = getelementptr i32, ptr addrspace(1) %9, i64 %301
  br i1 %101, label %351, label %349

349:                                              ; preds = %346
  %350 = atomicrmw add ptr addrspace(1) %348, i32 1 syncscope("agent") release, align 4
  br label %351

351:                                              ; preds = %349, %346
  %352 = phi i32 [ %350, %349 ], [ undef, %346 ]
  %353 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %352, i32 0)
  %354 = shl nsw i32 %227, 7
  %355 = add i32 %193, %354
  %356 = sub i32 %194, %355
  %357 = tail call i32 @llvm.smin.i32(i32 %356, i32 128)
  %358 = add i32 %353, 1
  %359 = icmp ne i32 %358, %357
  %brmerge17 = or i1 %101, %359
  br i1 %brmerge17, label %.critedge2, label %360

360:                                              ; preds = %351
  %361 = add i32 %273, 1
  %362 = getelementptr i32, ptr addrspace(1) %12, i64 %301
  %363 = add i32 0, 0
  %364 = add i32 0, 0
  fence syncscope("agent") acquire
  store atomic i32 %361, ptr addrspace(1) %362 syncscope("agent") release, align 4
  br label %.critedge2

.critedge2:                                       ; preds = %351, %360, %298
  %365 = add i32 %143, %94
  %366 = select i1 %299, i32 %365, i32 %38
  %367 = icmp slt i32 %366, %38
  br i1 %367, label %142, label %._crit_edge25

._crit_edge25:                                    ; preds = %.critedge2, %90
  ret void
}
