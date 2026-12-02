; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,early-cse,sroa,instsimplify,%simplifycfg,adce)" -enzyme-preopt=false -S | FileCheck %s

source_filename = "partial_int_window"
target triple = "x86_64-pc-linux-gnu"

define void @tester(i64* "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer}" %src, i64* "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer}" %dst) {
entry:
  %val = load i64, i64* %src, align 8
  store i64 %val, i64* %dst, align 8
  ret void
}

define void @test_derivative(i64* %src, i64* %dsrc1, i64* %dsrc2, i64* %dst, i64* %ddst1, i64* %ddst2) {
entry:
  call void (void (i64*, i64*)*, ...) @__enzyme_autodiff(void (i64*, i64*)* @tester, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", i64* %src, i64* %dsrc1, i64* %dsrc2, metadata !"enzyme_dup", i64* %dst, i64* %ddst1, i64* %ddst2)
  ret void
}

declare void @__enzyme_autodiff(void (i64*, i64*)*, ...)

; CHECK: define internal void @diffe2tester(i64* nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer}" %src, [2 x i64*] "enzyme_type_v"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer}" %"src'", i64* nocapture writeonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer}" %dst, [2 x i64*] "enzyme_type_v"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer}" %"dst'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[n0:.+]] = extractvalue [2 x i64*] %"src'", 0
; CHECK-NEXT:   %[[n1:.+]] = extractvalue [2 x i64*] %"src'", 1
; CHECK-NEXT:   %val = load i64, i64* %src, align 8, !alias.scope !0, !noalias !3
; CHECK-NEXT:   %[[n2:.+]] = extractvalue [2 x i64*] %"dst'", 0
; CHECK-NEXT:   %.sroa.15.0.extract.shift = lshr i64 %val, 32
; CHECK-NEXT:   %.sroa.15.0.extract.trunc = trunc i64 %.sroa.15.0.extract.shift to i32
; CHECK-NEXT:   %[[n3:.+]] = bitcast i64* %[[n2]] to i8*
; CHECK-NEXT:   %[[n4:.+]] = getelementptr inbounds i8, i8* %[[n3]], i64 4
; CHECK-NEXT:   %[[n5:.+]] = bitcast i8* %[[n4]] to i32*
; CHECK-NEXT:   store i32 %.sroa.15.0.extract.trunc, i32* %[[n5]], align 1, !alias.scope !6, !noalias !9
; CHECK-NEXT:   %[[n6:.+]] = extractvalue [2 x i64*] %"dst'", 1
; CHECK-NEXT:   %.sroa.1.0.extract.shift = lshr i64 %val, 32
; CHECK-NEXT:   %.sroa.1.0.extract.trunc = trunc i64 %.sroa.1.0.extract.shift to i32
; CHECK-NEXT:   %[[n7:.+]] = bitcast i64* %[[n6]] to i8*
; CHECK-NEXT:   %[[n8:.+]] = getelementptr inbounds i8, i8* %[[n7]], i64 4
; CHECK-NEXT:   %[[n9:.+]] = bitcast i8* %[[n8]] to i32*
; CHECK-NEXT:   store i32 %.sroa.1.0.extract.trunc, i32* %[[n9]], align 1, !alias.scope !12, !noalias !13
; CHECK-NEXT:   store i64 %val, i64* %dst, align 8, !alias.scope !14, !noalias !15
; CHECK-NEXT:   %[[n10:.+]] = load i64, i64* %[[n2]], align 8, !alias.scope !6, !noalias !9
; CHECK-NEXT:   %[[n11:.+]] = load i64, i64* %[[n6]], align 8, !alias.scope !12, !noalias !13
; CHECK-NEXT:   %[[n12:.+]] = bitcast i64* %[[n2]] to i32*
; CHECK-NEXT:   store i32 0, i32* %[[n12]], align 8, !alias.scope !6, !noalias !9
; CHECK-NEXT:   %[[n13:.+]] = bitcast i64* %[[n6]] to i32*
; CHECK-NEXT:   store i32 0, i32* %[[n13]], align 8, !alias.scope !12, !noalias !13
; CHECK-NEXT:   %.sroa.0.4.insert.mask = and i64 %[[n10]], 4294967295
; CHECK-NEXT:   %.sroa.3.12.insert.mask = and i64 %[[n11]], 4294967295
; CHECK-NEXT:   %"val'de.sroa.0.0.extract.trunc" = trunc i64 %.sroa.0.4.insert.mask to i8
; CHECK-NEXT:   %"val'de.sroa.5.0.extract.shift" = lshr i64 %.sroa.0.4.insert.mask, 8
; CHECK-NEXT:   %"val'de.sroa.5.0.extract.trunc" = trunc i64 %"val'de.sroa.5.0.extract.shift" to i8
; CHECK-NEXT:   %"val'de.sroa.6.0.extract.shift" = lshr i64 %.sroa.0.4.insert.mask, 16
; CHECK-NEXT:   %"val'de.sroa.6.0.extract.trunc" = trunc i64 %"val'de.sroa.6.0.extract.shift" to i8
; CHECK-NEXT:   %"val'de.sroa.7.0.extract.shift" = lshr i64 %.sroa.0.4.insert.mask, 24
; CHECK-NEXT:   %"val'de.sroa.7.0.extract.trunc" = trunc i64 %"val'de.sroa.7.0.extract.shift" to i8
; CHECK-NEXT:   %"val'de.sroa.8.0.extract.shift" = lshr i64 %.sroa.0.4.insert.mask, 32
; CHECK-NEXT:   %"val'de.sroa.8.0.extract.trunc" = trunc i64 %"val'de.sroa.8.0.extract.shift" to i32
; CHECK-NEXT:   %"val'de.sroa.8.0.insert.ext29" = zext i32 %"val'de.sroa.8.0.extract.trunc" to i64
; CHECK-NEXT:   %"val'de.sroa.8.0.insert.shift30" = shl i64 %"val'de.sroa.8.0.insert.ext29", 32
; CHECK-NEXT:   %"val'de.sroa.7.0.insert.ext22" = zext i8 %"val'de.sroa.7.0.extract.trunc" to i64
; CHECK-NEXT:   %"val'de.sroa.7.0.insert.shift23" = shl i64 %"val'de.sroa.7.0.insert.ext22", 24
; CHECK-NEXT:   %"val'de.sroa.7.0.insert.insert25" = or i64 %"val'de.sroa.8.0.insert.shift30", %"val'de.sroa.7.0.insert.shift23"
; CHECK-NEXT:   %"val'de.sroa.6.0.insert.ext18" = zext i8 %"val'de.sroa.6.0.extract.trunc" to i64
; CHECK-NEXT:   %"val'de.sroa.6.0.insert.shift19" = shl i64 %"val'de.sroa.6.0.insert.ext18", 16
; CHECK-NEXT:   %"val'de.sroa.6.0.insert.insert21" = or i64 %"val'de.sroa.7.0.insert.insert25", %"val'de.sroa.6.0.insert.shift19"
; CHECK-NEXT:   %"val'de.sroa.5.0.insert.ext14" = zext i8 %"val'de.sroa.5.0.extract.trunc" to i64
; CHECK-NEXT:   %"val'de.sroa.5.0.insert.shift15" = shl i64 %"val'de.sroa.5.0.insert.ext14", 8
; CHECK-NEXT:   %"val'de.sroa.5.0.insert.insert17" = or i64 %"val'de.sroa.6.0.insert.insert21", %"val'de.sroa.5.0.insert.shift15"
; CHECK-NEXT:   %"val'de.sroa.0.0.insert.ext11" = zext i8 %"val'de.sroa.0.0.extract.trunc" to i64
; CHECK-NEXT:   %"val'de.sroa.0.0.insert.insert13" = or i64 %"val'de.sroa.5.0.insert.insert17", %"val'de.sroa.0.0.insert.ext11"
; CHECK-NEXT:   %[[n14:.+]] = bitcast i64* %[[n0]] to float*
; CHECK-NEXT:   %[[n15:.+]] = bitcast i64* %[[n1]] to float*
; CHECK-NEXT:   %cast.alloca.sroa.0.0.extract.trunc = trunc i64 %"val'de.sroa.0.0.insert.insert13" to i32
; CHECK-NEXT:   %[[n16:.+]] = bitcast i32 %cast.alloca.sroa.0.0.extract.trunc to float
; CHECK-NEXT:   %cast.alloca2.sroa.0.0.extract.trunc = trunc i64 %.sroa.3.12.insert.mask to i32
; CHECK-NEXT:   %[[n17:.+]] = bitcast i32 %cast.alloca2.sroa.0.0.extract.trunc to float
; CHECK-NEXT:   %[[n18:.+]] = load float, float* %[[n14]], align 8, !alias.scope !16, !noalias !17
; CHECK-NEXT:   %[[n19:.+]] = fadd fast float %[[n18]], %[[n16]]
; CHECK-NEXT:   store float %[[n19]], float* %[[n14]], align 8, !alias.scope !16, !noalias !17
; CHECK-NEXT:   %[[n20:.+]] = load float, float* %[[n15]], align 8, !alias.scope !18, !noalias !19
; CHECK-NEXT:   %[[n21:.+]] = fadd fast float %[[n20]], %[[n17]]
; CHECK-NEXT:   store float %[[n21]], float* %[[n15]], align 8, !alias.scope !18, !noalias !19
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
