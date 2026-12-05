; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -instsimplify -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(instsimplify)" -enzyme-preopt=false -S | FileCheck %s

define <2 x double> @tester(<2 x double> %x, i32 %y) {
entry:
  %0 = tail call fast <2 x double> @llvm.powi.v2f64.i32(<2 x double> %x, i32 %y)
  ret <2 x double> %0
}

define <2 x double> @test_derivative(<2 x double> %x, i32 %y) {
entry:
  %0 = tail call <2 x double> (...) @__enzyme_fwddiff(<2 x double> (<2 x double>, i32)* nonnull @tester, <2 x double> %x, <2 x double> <double 1.0, double 1.0>, i32 %y)
  ret <2 x double> %0
}

declare <2 x double> @llvm.powi.v2f64.i32(<2 x double>, i32)

declare <2 x double> @__enzyme_fwddiff(...)

; CHECK: define internal <2 x double> @fwddiffetester(<2 x double> %x, <2 x double> %"x'", i32 %y)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[cmp:.+]] = icmp eq i32 %y, 0
; CHECK-NEXT:   %[[splatinsert:.+]] = insertelement <2 x i32> poison, i32 %y, i{{(32|64)}} 0
; CHECK-NEXT:   %[[splat:.+]] = shufflevector <2 x i32> %[[splatinsert]], <2 x i32> poison, <2 x i32> zeroinitializer
; CHECK-NEXT:   %[[sitofp:.+]] = sitofp <2 x i32> %[[splat]] to <2 x double>
; CHECK-NEXT:   %[[ym1:.+]] = sub i32 %y, 1
; CHECK-NEXT:   %[[newpow:.+]] = call fast <2 x double> @llvm.powi.v2f64.i32(<2 x double> %x, i32 %[[ym1]])
; CHECK-NEXT:   %[[mul:.+]] = fmul fast <2 x double> %[[sitofp]], %[[newpow]]
; CHECK-NEXT:   %[[dx:.+]] = fmul fast <2 x double> %"x'", %[[mul]]
; CHECK-NEXT:   %[[res:.+]] = select {{(fast )?}}i1 %[[cmp]], <2 x double> zeroinitializer, <2 x double> %[[dx]]
; CHECK-NEXT:   ret <2 x double> %[[res]]
; CHECK-NEXT: }
