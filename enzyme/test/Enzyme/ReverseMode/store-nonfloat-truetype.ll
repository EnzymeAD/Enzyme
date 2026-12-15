; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; A store of only pointers and integers has no adjoint, so the reverse pass
; does not need the shadow of %p, which would otherwise have to be cached
; since %pp is overwritten. This checks enzyme_truetype on the store first
; (handling e.g. a zero stored to a pointer) and otherwise checks all of the
; stored value's register (handling e.g. { i64, ptr }).

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; The stored data is known to be a pointer from enzyme_truetype on the store.
define void @zero_truetype(ptr %pp, ptr %r) {
entry:
  %p = load ptr, ptr %pp, align 8
  store i64 0, ptr %p, align 8, !enzyme_truetype !0
  store ptr %r, ptr %pp, align 8
  ret void
}

; The memory holds a float: the reverse pass zeroes its shadow.
define void @zero_double(ptr %pp, ptr %r) {
entry:
  %p = load ptr, ptr %pp, align 8
  store i64 0, ptr %p, align 8, !enzyme_truetype !1
  store ptr %r, ptr %pp, align 8
  ret void
}

; The value is an integer and a pointer, which no single type describes.
define void @int_and_ptr(ptr %pp, ptr %q, i64 %n, ptr %r) {
entry:
  %p = load ptr, ptr %pp, align 8
  %a = insertvalue { i64, ptr } undef, i64 %n, 0
  %b = insertvalue { i64, ptr } %a, ptr %q, 1
  store { i64, ptr } %b, ptr %p, align 8
  store ptr %r, ptr %pp, align 8
  ret void
}

; The value is an integer and a float: the reverse pass reads the shadow of
; the float.
define void @int_and_double(ptr %pp, ptr %xp, i64 %n, ptr %r) {
entry:
  %p = load ptr, ptr %pp, align 8
  %x = load double, ptr %xp, align 8
  %y = fmul double %x, %x
  %a = insertvalue { i64, double } undef, i64 %n, 0
  %b = insertvalue { i64, double } %a, double %y, 1
  store { i64, double } %b, ptr %p, align 8
  store ptr %r, ptr %pp, align 8
  ret void
}

define void @caller(ptr %pp, ptr %dpp, ptr %q, ptr %dq, ptr %r, ptr %dr, i64 %n) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @zero_truetype, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %r, ptr %dr)
  call void (...) @__enzyme_reverse(ptr @zero_truetype, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %r, ptr %dr, ptr %t1)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @zero_double, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %r, ptr %dr)
  call void (...) @__enzyme_reverse(ptr @zero_double, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %r, ptr %dr, ptr %t2)
  %t3 = call ptr (...) @__enzyme_augmentfwd(ptr @int_and_ptr, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, metadata !"enzyme_dup", ptr %r, ptr %dr)
  call void (...) @__enzyme_reverse(ptr @int_and_ptr, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, metadata !"enzyme_dup", ptr %r, ptr %dr, ptr %t3)
  %t4 = call ptr (...) @__enzyme_augmentfwd(ptr @int_and_double, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, metadata !"enzyme_dup", ptr %r, ptr %dr)
  call void (...) @__enzyme_reverse(ptr @int_and_double, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, metadata !"enzyme_dup", ptr %r, ptr %dr, ptr %t4)
  ret void
}

!0 = !{!"Pointer", i64 0}
!1 = !{!"Float@double", i64 0}

; CHECK-LABEL: define internal ptr @augmented_zero_truetype(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"p'ipl" = load ptr, ptr %"pp'", align 8
; CHECK-NEXT:   %p = load ptr, ptr %pp, align 8
; CHECK-NEXT:   store i64 0, ptr %"p'ipl", align 8
; CHECK-NEXT:   store i64 0, ptr %p, align 8
; CHECK-NEXT:   store ptr %"r'", ptr %"pp'", align 8
; CHECK-NEXT:   store ptr %r, ptr %pp, align 8
; CHECK-NEXT:   ret ptr null

; CHECK-LABEL: define internal ptr @augmented_zero_double(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[tape:.+]] = tail call noalias nonnull dereferenceable(8) dereferenceable_or_null(8) ptr @malloc(i64 8)
; CHECK-NEXT:   %"p'ipl" = load ptr, ptr %"pp'", align 8
; CHECK-NEXT:   store ptr %"p'ipl", ptr %[[tape]], align 8
; CHECK-NEXT:   %p = load ptr, ptr %pp, align 8
; CHECK-NEXT:   store i64 0, ptr %p, align 8
; CHECK-NEXT:   store ptr %"r'", ptr %"pp'", align 8
; CHECK-NEXT:   store ptr %r, ptr %pp, align 8
; CHECK-NEXT:   ret ptr %[[tape]]

; CHECK-LABEL: define internal void @diffezero_double(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[dp:.+]] = load ptr, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   store i64 0, ptr %[[dp]], align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal ptr @augmented_int_and_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"p'ipl" = load ptr, ptr %"pp'", align 8
; CHECK-NEXT:   %p = load ptr, ptr %pp, align 8
; CHECK-NEXT:   %"a'ipiv" = insertvalue { i64, ptr } zeroinitializer, i64 %n, 0
; CHECK-NEXT:   %a = insertvalue { i64, ptr } undef, i64 %n, 0
; CHECK-NEXT:   %"b'ipiv" = insertvalue { i64, ptr } %"a'ipiv", ptr %"q'", 1
; CHECK-NEXT:   %b = insertvalue { i64, ptr } %a, ptr %q, 1
; CHECK-NEXT:   store { i64, ptr } %"b'ipiv", ptr %"p'ipl", align 8
; CHECK-NEXT:   store { i64, ptr } %b, ptr %p, align 8
; CHECK-NEXT:   store ptr %"r'", ptr %"pp'", align 8
; CHECK-NEXT:   store ptr %r, ptr %pp, align 8
; CHECK-NEXT:   ret ptr null

; CHECK-LABEL: define internal void @diffeint_and_double(
; CHECK:   %"p'il_phi" = extractvalue { ptr, double } %truetape, 0
; CHECK:   load { i64, double }, ptr %"p'il_phi", align 8
