; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s

; A float and a flag packed into one i64. The mask clears the flag bit and
; keeps all bits of the float.
define float @tester(float %a, i1 %flag) {
entry:
  %ai = bitcast float %a to i32
  %aext = zext i32 %ai to i64
  %fext = zext i1 %flag to i64
  %fshl = shl nuw nsw i64 %fext, 32
  %pack = or i64 %fshl, %aext
  %clear = and i64 %pack, -4294967297
  %lo = trunc i64 %clear to i32
  %lof = bitcast i32 %lo to float
  %m = fmul float %lof, %lof
  ret float %m
}

define float @test_derivative(float %a, i1 %flag) {
entry:
  %0 = tail call float (...) @__enzyme_autodiff(float (float, i1)* nonnull @tester, float %a, i1 %flag)
  ret float %0
}

declare float @__enzyme_autodiff(...)

; CHECK: define internal { float } @diffetester(float %a, i1 %flag, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[m0:.+]] = fmul fast float %differeturn, %a
; CHECK-NEXT:   %[[m1:.+]] = fmul fast float %differeturn, %a
; CHECK-NEXT:   %[[add:.+]] = fadd fast float %[[m0]], %[[m1]]
; CHECK-NEXT:   %[[bc:.+]] = bitcast float %[[add]] to i32
; CHECK-NEXT:   %[[ext:.+]] = zext i32 %[[bc]] to i64
; CHECK-NEXT:   %[[and:.+]] = and i64 %[[ext]], -4294967297
; CHECK-NEXT:   %[[lo:.+]] = and i64 %[[and]], 4294967295
; CHECK-NEXT:   %[[tr:.+]] = trunc i64 %[[lo]] to i32
; CHECK-NEXT:   %[[res:.+]] = bitcast i32 %[[tr]] to float
; CHECK-NEXT:   %[[ins:.+]] = insertvalue { float } undef, float %[[res]], 0
; CHECK-NEXT:   ret { float } %[[ins]]
; CHECK-NEXT: }
