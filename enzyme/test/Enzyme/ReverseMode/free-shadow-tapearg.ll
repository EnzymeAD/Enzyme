; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S 2>&1 | FileCheck %s

; The shadow of %p is the only value on the tape of @helper, so in
; @diffehelper it is the tape argument itself rather than an instruction.
; Its free must still carry !enzyme_cache_free so nested AD recognizes it
; without warning "freeing without malloc".

declare void @__enzyme_autodiff(...)

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @keep(ptr) nofree "enzyme_inactive"

define internal void @helper(ptr %x) noinline {
entry:
  %p = call noalias ptr @malloc(i64 8)
  call void @keep(ptr %p)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %p, align 8
  %res = load double, ptr %p, align 8
  store double %res, ptr %x, align 8
  call void @free(ptr %p)
  ret void
}

define void @caller(ptr %x) {
entry:
  call void @helper(ptr %x)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  ret void
}

define void @test_derivative(ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @test_nested_derivative(ptr %x, ptr %dx, ptr %ddx, ptr %dddx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @test_derivative, metadata !"enzyme_dup", ptr %x, ptr %ddx, metadata !"enzyme_dup", ptr %dx, ptr %dddx)
  ret void
}

; CHECK-NOT: freeing without malloc

; CHECK-LABEL: define internal ptr @augmented_helper(ptr {{.*}}%x, ptr {{.*}}%"x'")
; CHECK:   %"p'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 8)
; CHECK:   ret ptr %"p'mi"

; CHECK-LABEL: define internal void @diffehelper(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr %"p'mi")
; CHECK:   call void @free(ptr nonnull %"p'mi"), !enzyme_cache_free ![[FREE:[0-9]+]]
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffediffehelper(
; CHECK-NOT: call void @free(
; CHECK:   ret void

; CHECK-DAG: ![[FREE]] = !{![[FREE_IN:[0-9]+]]}
; CHECK-DAG: ![[FREE_IN]] = distinct !{i1 false}
