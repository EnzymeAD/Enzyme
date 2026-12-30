; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-math-cse -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme-math-cse" -S | FileCheck %s

declare double @julia_sin(double) #0
declare double @julia_cos(double) #1
declare [2 x double] @julia_sincos(double) #2
declare double @llvm.sin.f64(double) #3
declare double @llvm.cos.f64(double) #3

; Dominating 2-return sincos satisfies both @llvm.sin.f64 and @llvm.cos.f64.
define double @test_dedup_from_sincos(double %x) {
entry:
  %sc = call [2 x double] @julia_sincos(double %x)
  %s = call fast double @llvm.sin.f64(double %x)
  %c = call fast double @llvm.cos.f64(double %x)
  %r = fadd double %s, %c
  ret double %r
}

; CHECK-LABEL: define double @test_dedup_from_sincos(double %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %sc = call [2 x double] @julia_sincos(double %x)
; CHECK-NOT:    @llvm.sin.f64
; CHECK-NOT:    @llvm.cos.f64
; CHECK-NEXT:   %[[S:.+]] = extractvalue [2 x double] %sc, 0
; CHECK-NEXT:   %[[C:.+]] = extractvalue [2 x double] %sc, 1
; CHECK-NEXT:   %r = fadd double %[[S]], %[[C]]
; CHECK-NEXT:   ret double %r

; Same-block throwing sin + cos fuses into a single throwing sincos.
define double @test_fuse_same_bb(double %x) {
entry:
  %s = call double @julia_sin(double %x)
  %c = call double @julia_cos(double %x)
  %r = fadd double %s, %c
  ret double %r
}

; CHECK-LABEL: define double @test_fuse_same_bb(double %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SC:.+]] = call [2 x double] @julia_sincos(double %x)
; CHECK-NEXT:   %[[S:.+]] = extractvalue [2 x double] %[[SC]], 0
; CHECK-NEXT:   %[[C:.+]] = extractvalue [2 x double] %[[SC]], 1
; CHECK-NOT:    @julia_sin
; CHECK-NOT:    @julia_cos
; CHECK-NEXT:   %r = fadd double %[[S]], %[[C]]
; CHECK-NEXT:   ret double %r

; Cross-block fusion when second call is nounwind, plus sibling block reuse.
define double @test_fuse_cross_bb_siblings(i1 %cond, double %x) {
entry:
  %s = call double @julia_sin(double %x)
  br i1 %cond, label %left, label %right
left:
  %c1 = call fast double @llvm.cos.f64(double %x)
  %r1 = fadd double %s, %c1
  br label %merge
right:
  %c2 = call fast double @llvm.cos.f64(double %x)
  %r2 = fsub double %s, %c2
  br label %merge
merge:
  %res = phi double [ %r1, %left ], [ %r2, %right ]
  ret double %res
}

; CHECK-LABEL: define double @test_fuse_cross_bb_siblings(i1 %cond, double %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SC:.+]] = call [2 x double] @julia_sincos(double %x)
; CHECK-NEXT:   %[[S:.+]] = extractvalue [2 x double] %[[SC]], 0
; CHECK-NEXT:   %[[C:.+]] = extractvalue [2 x double] %[[SC]], 1
; CHECK-NOT:    @julia_sin
; CHECK-NOT:    @llvm.cos.f64
; CHECK: left:
; CHECK-NEXT:   %r1 = fadd double %[[S]], %[[C]]
; CHECK: right:
; CHECK-NEXT:   %[[C2:.+]] = extractvalue [2 x double] %[[SC]], 1
; CHECK-NEXT:   %r2 = fsub double %[[S]], %[[C2]]

; Soundness: nounwind @llvm.sin + @llvm.cos must NOT fuse into a
; potentially-throwing @julia_sincos.
define double @test_no_fuse_nounwind_into_throwing(double %x) {
entry:
  %s = call double @llvm.sin.f64(double %x)
  %c = call double @llvm.cos.f64(double %x)
  %r = fadd double %s, %c
  ret double %r
}

; CHECK-LABEL: define double @test_no_fuse_nounwind_into_throwing(double %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %s = call double @llvm.sin.f64(double %x)
; CHECK-NEXT:   %c = call double @llvm.cos.f64(double %x)
; CHECK-NOT:    @julia_sincos
; CHECK-NEXT:   %r = fadd double %s, %c
; CHECK-NEXT:   ret double %r

attributes #0 = { nofree noinline nosync willreturn readnone "enzyme_math"="sin" }
attributes #1 = { nofree noinline nosync willreturn readnone "enzyme_math"="cos" }
attributes #2 = { nofree noinline nosync willreturn readnone "enzyme_math"="__fd_sincos_1" }
attributes #3 = { nofree nosync nounwind speculatable willreturn readnone }
