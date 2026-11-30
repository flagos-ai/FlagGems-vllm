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
  %97 = icmp ne i32 %26, 0
  %98 = and i1 %97, %82
  %99 = add nsw i32 %26, -1
  %100 = mul nsw i32 %28, %99
  %101 = sext i32 %100 to i64
  %102 = getelementptr i32, ptr addrspace(1) %8, i64 %101
  %103 = extractelement <2 x i32> %bc8, i64 0
  %104 = extractelement <2 x i32> %bc8, i64 1
  %105 = extractelement <2 x i32> %bc9, i64 0
  %106 = extractelement <2 x i32> %bc9, i64 1
  %107 = zext i32 %96 to i64
  %108 = icmp eq i32 %26, 0
  %109 = icmp sgt i32 %20, 0
  %.not10 = icmp eq i32 %18, 0
  %brmerge14 = or i1 %97, %.not10
  %110 = mul i32 %15, %24
  %111 = sext i32 %110 to i64
  %112 = getelementptr i32, ptr addrspace(1) %10, i64 %111
  br label %113

113:                                              ; preds = %.lr.ph24, %.critedge2
  %114 = phi i32 [ %92, %.lr.ph24 ], [ %325, %.critedge2 ]
  %115 = phi i32 [ 0, %.lr.ph24 ], [ %167, %.critedge2 ]
  %116 = phi i32 [ 0, %.lr.ph24 ], [ %166, %.critedge2 ]
  %117 = phi i32 [ 0, %.lr.ph24 ], [ %165, %.critedge2 ]
  %118 = phi i32 [ 0, %.lr.ph24 ], [ %164, %.critedge2 ]
  %119 = phi i32 [ 0, %.lr.ph24 ], [ %163, %.critedge2 ]
  %.not = icmp slt i32 %114, %117
  br i1 %.not, label %162, label %120

120:                                              ; preds = %113
  %121 = icmp sle i32 %47, %114
  %122 = zext i1 %121 to i32
  %123 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %122)
  %124 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %123, i32 0)
  %125 = icmp sle i32 %55, %114
  %126 = zext i1 %125 to i32
  %127 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %126)
  %128 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %127, i32 0)
  %129 = add i32 %128, %124
  %130 = icmp sle i32 %63, %114
  %131 = zext i1 %130 to i32
  %132 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %131)
  %133 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %132, i32 0)
  %134 = add i32 %129, %133
  %135 = add i32 %134, -1
  %136 = icmp slt i32 %135, 64
  %137 = icmp slt i32 %135, 128
  %138 = select i1 %137, i32 %55, i32 %63
  %139 = select i1 %136, i32 %47, i32 %138
  %140 = icmp slt i32 %134, 64
  %141 = icmp slt i32 %134, 128
  %142 = select i1 %141, i32 %55, i32 %63
  %143 = select i1 %140, i32 %47, i32 %142
  %144 = select i1 %141, i32 %75, i32 %81
  %145 = select i1 %140, i32 %69, i32 %144
  %146 = icmp sgt i32 %134, 0
  %147 = shl i32 %135, 2
  %148 = and i32 %147, 252
  %149 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %148, i32 %139)
  %150 = select i1 %146, i32 %149, i32 0
  %151 = shl i32 %134, 2
  %152 = and i32 %151, 252
  %153 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %152, i32 %143)
  %154 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %152, i32 %145)
  br i1 %98, label %155, label %159

155:                                              ; preds = %120
  %156 = sext i32 %134 to i64
  %157 = getelementptr i32, ptr addrspace(1) %102, i64 %156
  %158 = load <1 x i32>, ptr addrspace(1) %157, align 4
  br label %159

159:                                              ; preds = %155, %120
  %160 = phi <1 x i32> [ %158, %155 ], [ zeroinitializer, %120 ]
  %161 = extractelement <1 x i32> %160, i64 0
  br label %162

162:                                              ; preds = %159, %113
  %163 = phi i32 [ %134, %159 ], [ %119, %113 ]
  %164 = phi i32 [ %150, %159 ], [ %118, %113 ]
  %165 = phi i32 [ %153, %159 ], [ %117, %113 ]
  %166 = phi i32 [ %154, %159 ], [ %116, %113 ]
  %167 = phi i32 [ %161, %159 ], [ %115, %113 ]
  %168 = sub i32 %114, %164
  %169 = icmp sle i32 %167, %168
  %170 = and i1 %82, %169
  %171 = zext i1 %170 to i32
  %172 = tail call i32 asm "v_cmp_ne_u32_e64 vcc, $1, 0\0A\09s_bcnt1_i32_b64 $0, vcc", "=s,v,~{vcc}"(i32 %171)
  %173 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %172, i32 0)
  %174 = add i32 %173, -1
  %175 = shl i32 %174, 2
  %176 = and i32 %175, 252
  %177 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %176, i32 %167)
  %178 = mul i32 %163, %15
  %179 = add i32 %174, %178
  %180 = mul i32 %179, %29
  %181 = sext i32 %180 to i64
  %182 = getelementptr i32, ptr addrspace(1) %34, i64 %181
  %183 = sext i32 %168 to i64
  %184 = getelementptr i32, ptr addrspace(1) %182, i64 %183
  %185 = sub i32 0, %177
  %186 = sext i32 %185 to i64
  %187 = getelementptr i32, ptr addrspace(1) %184, i64 %186
  %188 = load <1 x i32>, ptr addrspace(1) %187, align 4
  %189 = extractelement <1 x i32> %188, i64 0
  %190 = icmp sgt i32 %189, -1
  %191 = icmp slt i32 %189, %29
  %192 = and i1 %190, %191
  %brmerge = or i1 %192, %97
  %.mux = select i1 %192, i32 %189, i32 0
  br i1 %brmerge, label %195, label %193

193:                                              ; preds = %162
  %194 = atomicrmw xchg ptr addrspace(1) %11, i32 32 release, align 4
  br label %195

195:                                              ; preds = %162, %193
  %196 = phi i32 [ %.mux, %162 ], [ 0, %193 ]
  %197 = udiv i32 %196, 6
  %.frozen = freeze i32 %168
  %198 = sdiv i32 %.frozen, 128
  %199 = mul i32 %198, 128
  %.decomposed = sub i32 %.frozen, %199
  %200 = add i32 %166, %198
  %201 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %176, i32 %103)
  %202 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %176, i32 %104)
  %203 = insertelement <2 x i32> poison, i32 %201, i64 0
  %204 = insertelement <2 x i32> %203, i32 %202, i64 1
  %205 = bitcast <2 x i32> %204 to i64
  %206 = inttoptr i64 %205 to ptr addrspace(1)
  %207 = mul i32 %197, 640
  %208 = sext i32 %207 to i64
  %209 = getelementptr i64, ptr addrspace(1) %206, i64 %208
  %210 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %176, i32 %105)
  %211 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %176, i32 %106)
  %212 = insertelement <2 x i32> poison, i32 %210, i64 0
  %213 = insertelement <2 x i32> %212, i32 %211, i64 1
  %214 = bitcast <2 x i32> %213 to i64
  %215 = inttoptr i64 %214 to ptr addrspace(1)
  %216 = zext i32 %197 to i64
  %217 = getelementptr float, ptr addrspace(1) %215, i64 %216
  %218 = load <1 x float>, ptr addrspace(1) %217, align 4
  %219 = getelementptr i64, ptr addrspace(1) %209, i64 %107
  %220 = load <1 x i64>, ptr addrspace(1) %219, align 8, !nontemporal !{i32 1}
  %221 = getelementptr i8, ptr addrspace(1) %219, i64 8
  %222 = load <1 x i64>, ptr addrspace(1) %221, align 8, !nontemporal !{i32 1}
  %223 = getelementptr i8, ptr addrspace(1) %219, i64 1024
  %224 = load <1 x i64>, ptr addrspace(1) %223, align 8, !nontemporal !{i32 1}
  %225 = getelementptr i8, ptr addrspace(1) %219, i64 1032
  %226 = load <1 x i64>, ptr addrspace(1) %225, align 8, !nontemporal !{i32 1}
  %227 = getelementptr i8, ptr addrspace(1) %219, i64 2048
  %228 = load <1 x i64>, ptr addrspace(1) %227, align 8, !nontemporal !{i32 1}
  %229 = getelementptr i8, ptr addrspace(1) %219, i64 2056
  %230 = load <1 x i64>, ptr addrspace(1) %229, align 8, !nontemporal !{i32 1}
  %231 = getelementptr i8, ptr addrspace(1) %219, i64 3072
  %232 = load <1 x i64>, ptr addrspace(1) %231, align 8, !nontemporal !{i32 1}
  %233 = getelementptr i8, ptr addrspace(1) %219, i64 3080
  %234 = load <1 x i64>, ptr addrspace(1) %233, align 8, !nontemporal !{i32 1}
  %235 = getelementptr i8, ptr addrspace(1) %219, i64 4096
  %236 = load <1 x i64>, ptr addrspace(1) %235, align 8, !nontemporal !{i32 1}
  %237 = getelementptr i8, ptr addrspace(1) %219, i64 4104
  %238 = load <1 x i64>, ptr addrspace(1) %237, align 8, !nontemporal !{i32 1}
  br i1 %93, label %239, label %242

239:                                              ; preds = %195
  %.frozen45 = freeze i32 %200
  %.frozen46 = freeze i32 %19
  %240 = sdiv i32 %.frozen45, %.frozen46
  %241 = mul i32 %240, %.frozen46
  %.decomposed47 = sub i32 %.frozen45, %241
  br label %242

242:                                              ; preds = %239, %195
  %243 = phi i32 [ %.decomposed47, %239 ], [ %200, %195 ]
  %244 = phi i32 [ %240, %239 ], [ 0, %195 ]
  %245 = icmp sgt i32 %244, 0
  br i1 %245, label %246, label %269

246:                                              ; preds = %242
  %247 = sext i32 %243 to i64
  %248 = getelementptr i32, ptr addrspace(1) %13, i64 %247
  br i1 %108, label %249, label %251

249:                                              ; preds = %246
  %250 = atomicrmw or ptr addrspace(1) %248, i32 0 syncscope("agent") acquire, align 4
  br label %251

251:                                              ; preds = %249, %246
  %252 = phi i32 [ %250, %249 ], [ undef, %246 ]
  %253 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %252, i32 0)
  %254 = icmp slt i32 %253, %244
  %255 = and i1 %254, %109
  br i1 %255, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %251, %259
  %256 = phi i32 [ %262, %259 ], [ 0, %251 ]
  br i1 %108, label %257, label %259

257:                                              ; preds = %.lr.ph
  %258 = atomicrmw or ptr addrspace(1) %248, i32 0 syncscope("agent") acquire, align 4
  br label %259

259:                                              ; preds = %257, %.lr.ph
  %260 = phi i32 [ %258, %257 ], [ undef, %.lr.ph ]
  %261 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %260, i32 0)
  %262 = add nuw nsw i32 %256, 1
  %263 = icmp slt i32 %261, %244
  %264 = icmp slt i32 %262, %20
  %265 = and i1 %263, %264
  br i1 %265, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %259, %251
  %.lcssa21 = phi i32 [ %253, %251 ], [ %261, %259 ]
  %.lcssa = phi i1 [ %254, %251 ], [ %263, %259 ]
  %266 = icmp sge i32 %.lcssa21, %244
  %brmerge.not = and i1 %108, %.lcssa
  br i1 %brmerge.not, label %267, label %269

267:                                              ; preds = %._crit_edge
  %268 = atomicrmw xchg ptr addrspace(1) %11, i32 39 release, align 4
  br label %269

269:                                              ; preds = %._crit_edge, %267, %242
  %270 = phi i1 [ %266, %._crit_edge ], [ true, %242 ], [ false, %267 ]
  br i1 %270, label %271, label %.critedge2

271:                                              ; preds = %269
  %272 = sext i32 %243 to i64
  %273 = shl nsw i64 %272, 7
  %274 = sext i32 %.decomposed to i64
  %275 = add nsw i64 %273, %274
  %.idx = mul nsw i64 %275, 5120
  %276 = getelementptr i8, ptr addrspace(1) %3, i64 %.idx
  %277 = getelementptr i64, ptr addrspace(1) %276, i64 %107
  store <1 x i64> %220, ptr addrspace(1) %277, align 8, !nontemporal !{i32 1}
  %278 = getelementptr i8, ptr addrspace(1) %277, i64 8
  store <1 x i64> %222, ptr addrspace(1) %278, align 8, !nontemporal !{i32 1}
  %279 = getelementptr i8, ptr addrspace(1) %276, i64 1024
  %280 = getelementptr i64, ptr addrspace(1) %279, i64 %107
  store <1 x i64> %224, ptr addrspace(1) %280, align 8, !nontemporal !{i32 1}
  %281 = getelementptr i8, ptr addrspace(1) %280, i64 8
  store <1 x i64> %226, ptr addrspace(1) %281, align 8, !nontemporal !{i32 1}
  %282 = getelementptr i8, ptr addrspace(1) %276, i64 2048
  %283 = getelementptr i64, ptr addrspace(1) %282, i64 %107
  store <1 x i64> %228, ptr addrspace(1) %283, align 8, !nontemporal !{i32 1}
  %284 = getelementptr i8, ptr addrspace(1) %283, i64 8
  store <1 x i64> %230, ptr addrspace(1) %284, align 8, !nontemporal !{i32 1}
  %285 = getelementptr i8, ptr addrspace(1) %276, i64 3072
  %286 = getelementptr i64, ptr addrspace(1) %285, i64 %107
  store <1 x i64> %232, ptr addrspace(1) %286, align 8, !nontemporal !{i32 1}
  %287 = getelementptr i8, ptr addrspace(1) %286, i64 8
  store <1 x i64> %234, ptr addrspace(1) %287, align 8, !nontemporal !{i32 1}
  %288 = getelementptr i8, ptr addrspace(1) %276, i64 4096
  %289 = getelementptr i64, ptr addrspace(1) %288, i64 %107
  store <1 x i64> %236, ptr addrspace(1) %289, align 8, !nontemporal !{i32 1}
  %290 = getelementptr i8, ptr addrspace(1) %289, i64 8
  store <1 x i64> %238, ptr addrspace(1) %290, align 8, !nontemporal !{i32 1}
  br i1 %97, label %.critedge, label %291

291:                                              ; preds = %271
  %292 = shl i32 %243, 7
  %293 = sext i32 %292 to i64
  %294 = getelementptr float, ptr addrspace(1) %4, i64 %293
  %295 = getelementptr float, ptr addrspace(1) %294, i64 %274
  store <1 x float> %218, ptr addrspace(1) %295, align 4
  %296 = sext i32 %114 to i64
  %297 = getelementptr i32, ptr addrspace(1) %5, i64 %296
  %298 = mul i32 %174, %29
  %299 = add i32 %196, %298
  %300 = insertelement <1 x i32> poison, i32 %299, i64 0
  store <1 x i32> %300, ptr addrspace(1) %297, align 4
  br label %.critedge

.critedge:                                        ; preds = %271, %291
  br i1 %brmerge14, label %305, label %301

301:                                              ; preds = %.critedge
  %302 = sext i32 %174 to i64
  %303 = getelementptr i32, ptr addrspace(1) %112, i64 %302
  %304 = atomicrmw add ptr addrspace(1) %303, i32 1 syncscope("agent") monotonic, align 4
  br label %305

305:                                              ; preds = %.critedge, %301
  %306 = tail call i32 asm sideeffect "s_waitcnt vmcnt(0)", "=s,s,~{memory}"(i32 %200)
  %307 = getelementptr i32, ptr addrspace(1) %9, i64 %272
  br i1 %97, label %310, label %308

308:                                              ; preds = %305
  %309 = atomicrmw add ptr addrspace(1) %307, i32 1 syncscope("agent") release, align 4
  br label %310

310:                                              ; preds = %308, %305
  %311 = phi i32 [ %309, %308 ], [ undef, %305 ]
  %312 = tail call i32 @llvm.amdgcn.readlane.i32(i32 %311, i32 0)
  %313 = shl nsw i32 %198, 7
  %314 = add i32 %164, %313
  %315 = sub i32 %165, %314
  %316 = tail call i32 @llvm.smin.i32(i32 %315, i32 128)
  %317 = add i32 %312, 1
  %318 = icmp ne i32 %317, %316
  %brmerge17 = or i1 %97, %318
  br i1 %brmerge17, label %.critedge2, label %319

319:                                              ; preds = %310
  %320 = add i32 %244, 1
  %321 = getelementptr i32, ptr addrspace(1) %12, i64 %272
  %322 = add i32 0, 0
  %323 = add i32 0, 0
  fence syncscope("agent") acquire
  store atomic i32 %320, ptr addrspace(1) %321 syncscope("agent") release, align 4
  br label %.critedge2

.critedge2:                                       ; preds = %310, %319, %269
  %324 = add i32 %114, %94
  %325 = select i1 %270, i32 %324, i32 %38
  %326 = icmp slt i32 %325, %38
  br i1 %326, label %113, label %._crit_edge25

._crit_edge25:                                    ; preds = %.critedge2, %90
  ret void
}
