; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-math-cse -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme-math-cse" -S | FileCheck %s

declare double @julia_sin(double) #0
declare double @julia_cos(double) #1
declare double @julia_exp(double) #2
declare float @julia_sinf(float) #3
declare double @llvm.sin.f64(double) #4
declare double @llvm.cos.f64(double) #4
declare double @llvm.exp.f64(double) #4
declare float @llvm.sin.f32(float) #4

; Basic deduplication: dominating enzyme_math calls (even without nounwind)
; satisfy dominated nounwind @llvm.* intrinsics on the same operand.
define double @test_dedup_sin_cos(double %x, double %d) {
entry:
  %s0 = call double @julia_sin(double %x)
  %c0 = call double @julia_cos(double %x)
  %c1 = call fast double @llvm.cos.f64(double %x)
  %s1 = call fast double @llvm.sin.f64(double %x)
  %a = fmul fast double %d, %c1
  %b = fmul fast double %d, %s1
  %r = fsub fast double %a, %b
  ret double %r
}

; CHECK-LABEL: define double @test_dedup_sin_cos(double %x, double %d)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %s0 = call double @julia_sin(double %x)
; CHECK-NEXT:   %c0 = call double @julia_cos(double %x)
; CHECK-NOT:    @llvm.cos.f64
; CHECK-NOT:    @llvm.sin.f64
; CHECK-NEXT:   %a = fmul fast double %d, %c0
; CHECK-NEXT:   %b = fmul fast double %d, %s0
; CHECK-NEXT:   %r = fsub fast double %a, %b
; CHECK-NEXT:   ret double %r

; Single-precision suffix normalization ("sinf" -> "sin" for float).
define float @test_dedup_sinf(float %x) {
entry:
  %s0 = call float @julia_sinf(float %x)
  %s1 = call fast float @llvm.sin.f32(float %x)
  %r = fadd float %s0, %s1
  ret float %r
}

; CHECK-LABEL: define float @test_dedup_sinf(float %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %s0 = call float @julia_sinf(float %x)
; CHECK-NOT:    @llvm.sin.f32
; CHECK-NEXT:   %r = fadd float %s0, %s0
; CHECK-NEXT:   ret float %r

; Soundness: nounwind @llvm.sin.f64 must NOT replace potentially-throwing @julia_sin.
define double @test_no_drop_throw(double %x) {
entry:
  %s0 = call double @llvm.sin.f64(double %x)
  %s1 = call double @julia_sin(double %x)
  %r = fadd double %s0, %s1
  ret double %r
}

; CHECK-LABEL: define double @test_no_drop_throw(double %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %s0 = call double @llvm.sin.f64(double %x)
; CHECK-NEXT:   %s1 = call double @julia_sin(double %x)
; CHECK-NEXT:   %r = fadd double %s0, %s1
; CHECK-NEXT:   ret double %r

; Non-dominating sibling branches must NOT CSE across each other.
define double @test_non_dominating(i1 %cond, double %x) {
entry:
  br i1 %cond, label %left, label %right
left:
  %e1 = call double @julia_exp(double %x)
  br label %merge
right:
  %e2 = call double @llvm.exp.f64(double %x)
  br label %merge
merge:
  %res = phi double [ %e1, %left ], [ %e2, %right ]
  ret double %res
}

; CHECK-LABEL: define double @test_non_dominating(i1 %cond, double %x)
; CHECK: left:
; CHECK-NEXT:   %e1 = call double @julia_exp(double %x)
; CHECK: right:
; CHECK-NEXT:   %e2 = call double @llvm.exp.f64(double %x)

; Fast-math flag intersection: merging fast dominating call with strict
; dominated call clears fast flags on the surviving call.
define double @test_fmf_intersect(double %x) {
entry:
  %e0 = call fast double @llvm.exp.f64(double %x)
  %e1 = call double @llvm.exp.f64(double %x)
  %r = fadd double %e0, %e1
  ret double %r
}

; CHECK-LABEL: define double @test_fmf_intersect(double %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %e0 = call double @llvm.exp.f64(double %x)
; CHECK-NEXT:   %r = fadd double %e0, %e0
; CHECK-NEXT:   ret double %r

attributes #0 = { nofree noinline nosync willreturn readnone "enzyme_math"="sin" }
attributes #1 = { nofree noinline nosync willreturn readnone "enzyme_math"="cos" }
attributes #2 = { nofree noinline nosync willreturn readnone "enzyme_math"="exp" }
attributes #3 = { nofree noinline nosync willreturn readnone "enzyme_math"="sinf" }
attributes #4 = { nofree nosync nounwind speculatable willreturn readnone }
