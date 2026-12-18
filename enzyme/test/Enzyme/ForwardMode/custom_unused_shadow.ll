; REQUIRES: enzyme_test_plugin
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme %loadTestCallHandler -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme %loadTestCallHandler -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

;;; Verify that forward-mode custom call handlers receive `*shadowReturn == null`
;;; when the call's shadow return is not needed (matching reverse mode), avoiding
;;; dangling uses on erased shadow placeholders of operands, while still
;;; receiving a non-null `*shadowReturn` when the shadow return is used.

@.str = private unnamed_addr constant [6 x i8] c"%.1f\0A\00", align 1

declare double @__enzyme_fwddiff(...)
declare i32 @printf(ptr, ...)

define ptr @__enzyme_test_fwd_arg_shadow(ptr %p) noinline readonly {
entry:
  ret ptr %p
}

define double @unused_shadow_load(ptr %arr, double %x) {
entry:
  %p = load ptr, ptr %arr, align 8
  %f = call ptr @__enzyme_test_fwd_arg_shadow(ptr %p)
  %n = load i64, ptr %f, align 8
  %nf = sitofp i64 %n to double
  %res = fmul double %nf, %x
  ret double %res
}

define double @used_shadow_load(ptr %arr) {
entry:
  %p = load ptr, ptr %arr, align 8
  %f = call ptr @__enzyme_test_fwd_arg_shadow(ptr %p)
  %v = load double, ptr %f, align 8
  ret double %v
}

define double @d_unused(ptr %arr, ptr %darr, double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @unused_shadow_load, metadata !"enzyme_dup", ptr %arr, ptr %darr, metadata !"enzyme_dup", double %x, double %dx)
  ret double %r
}

define double @d_used(ptr %arr, ptr %darr) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @used_shadow_load, metadata !"enzyme_dup", ptr %arr, ptr %darr)
  ret double %r
}

define i32 @main() {
entry:
  %len = alloca i64, align 8
  store i64 5, ptr %len, align 8
  %dlen = alloca i64, align 8
  store i64 0, ptr %dlen, align 8
  %arr1 = alloca ptr, align 8
  store ptr %len, ptr %arr1, align 8
  %darr1 = alloca ptr, align 8
  store ptr %dlen, ptr %darr1, align 8
  %r1 = call double @d_unused(ptr %arr1, ptr %darr1, double 3.000000e+00, double 2.000000e+00)
  %p1 = call i32 (ptr, ...) @printf(ptr @.str, double %r1)

  %val = alloca double, align 8
  store double 4.000000e+00, ptr %val, align 8
  %dval = alloca double, align 8
  store double 7.500000e+00, ptr %dval, align 8
  %arr2 = alloca ptr, align 8
  store ptr %val, ptr %arr2, align 8
  %darr2 = alloca ptr, align 8
  store ptr %dval, ptr %darr2, align 8
  %r2 = call double @d_used(ptr %arr2, ptr %darr2)
  %p2 = call i32 (ptr, ...) @printf(ptr @.str, double %r2)
  ret i32 0
}

; CHECK-LABEL: define internal double @fwddiffeunused_shadow_load(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %p = load ptr, ptr %arr, align 8
; CHECK-NEXT:   %f = call ptr @__enzyme_test_fwd_arg_shadow(ptr %p)
; CHECK-NEXT:   %n = load i64, ptr %f, align 8
; CHECK-NEXT:   %nf = sitofp i64 %n to double
; CHECK-NEXT:   %[[RES:.*]] = fmul fast double %"x'", %nf
; CHECK-NEXT:   ret double %[[RES]]

; CHECK-LABEL: define internal double @fwddiffeused_shadow_load(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"p'ipl" = load ptr, ptr %"arr'", align 8
; CHECK-NEXT:   %p = load ptr, ptr %arr, align 8
; CHECK-NEXT:   %f = call ptr @__enzyme_test_fwd_arg_shadow(ptr %p)
; CHECK-NEXT:   %"v'ipl" = load double, ptr %"p'ipl", align 8
; CHECK-NEXT:   ret double %"v'ipl"

; EVAL: 10.0
; EVAL: 7.5
