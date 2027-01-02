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

define float @test_fwd(float %a, float %da, i1 %flag) {
entry:
  %0 = tail call float (...) @__enzyme_fwddiff(float (float, i1)* nonnull @tester, float %a, float %da, i1 %flag)
  ret float %0
}

declare float @__enzyme_fwddiff(...)

; CHECK: define internal float @fwddiffetester(float %a, float %"a'", i1 %flag)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"ai'ipc" = bitcast float %"a'" to i32
; CHECK-NEXT:   %"aext'ipc" = zext i32 %"ai'ipc" to i64
; CHECK-NEXT:   %[[and:.+]] = and i64 %"aext'ipc", -4294967297
; CHECK-NEXT:   %"lo'ipc" = trunc i64 %[[and]] to i32
; CHECK-NEXT:   %"lof'ipc" = bitcast i32 %"lo'ipc" to float
; CHECK-NEXT:   %[[m0:.+]] = fmul fast float %"lof'ipc", %a
; CHECK-NEXT:   %[[m1:.+]] = fmul fast float %"lof'ipc", %a
; CHECK-NEXT:   %[[add:.+]] = fadd fast float %[[m0]], %[[m1]]
; CHECK-NEXT:   ret float %[[add]]
; CHECK-NEXT: }
