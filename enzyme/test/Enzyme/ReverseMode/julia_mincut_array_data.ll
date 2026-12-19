; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; On Julia 1.10 the data pointer of an array (%data) is an addrspace(13)
; pointer loaded from the array object. The reverse pass of inner needs %y. It
; can reload %y from the array, but the array (%a) and the index (%i) are read
; from fields of %m that are overwritten afterwards, so those two must be
; cached. The min cut first picks the one value computed from both, the element
; pointer %ep. That is not cacheable, so the values it is computed from are
; cached instead. Those are %a and %i, and not %data: the reverse pass always
; reloads a data pointer from its array, and the GC cannot track one held in
; the tape.

define internal double @inner(ptr addrspace(10) %m, double %x) {
entry:
  %mp = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %a = load ptr addrspace(10), ptr addrspace(11) %mp, align 8, !tbaa !0
  %ip = getelementptr inbounds i8, ptr addrspace(11) %mp, i64 8
  %i = load i64, ptr addrspace(11) %ip, align 8, !tbaa !0
  %ap = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
  %data = load ptr addrspace(13), ptr addrspace(11) %ap, align 8, !tbaa !6
  %ep = getelementptr inbounds double, ptr addrspace(13) %data, i64 %i
  %y = load double, ptr addrspace(13) %ep, align 8, !tbaa !9
  store ptr addrspace(10) null, ptr addrspace(11) %mp, align 8, !tbaa !0
  store i64 0, ptr addrspace(11) %ip, align 8, !tbaa !0
  %r = fmul double %y, %x
  ret double %r
}

; The result of inner is used again, so inner is differentiated in split mode.
define double @outer(ptr addrspace(10) %m, double %x) {
entry:
  %r = call double @inner(ptr addrspace(10) %m, double %x)
  %r2 = fmul double %r, %r
  ret double %r2
}

declare double @__enzyme_autodiff(...)

define double @test(ptr addrspace(10) %m, double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_const", ptr addrspace(10) %m, metadata !"enzyme_out", double %x)
  ret double %r
}

!0 = !{!1, !1, i64 0}
!1 = !{!"jtbaa_mutab", !2, i64 0}
!2 = !{!"jtbaa_value", !3, i64 0}
!3 = !{!"jtbaa_data", !4, i64 0}
!4 = !{!"jtbaa", !5, i64 0}
!5 = !{!"jtbaa"}
!6 = !{!7, !7, i64 0}
!7 = !{!"jtbaa_arrayptr", !8, i64 0}
!8 = !{!"jtbaa_array", !4, i64 0}
!9 = !{!10, !10, i64 0}
!10 = !{!"jtbaa_arraybuf", !3, i64 0}

; The tape of the augmented inner holds the array and the index.
; CHECK: define internal { { ptr addrspace(10), i64 }, double } @augmented_inner(
; CHECK: %[[tape:.+]] = alloca { { ptr addrspace(10), i64 }, double }
; CHECK: %a = load ptr addrspace(10), ptr addrspace(11) %mp
; CHECK-NEXT: store ptr addrspace(10) %a, ptr %[[tape]]
; CHECK: %i = load i64, ptr addrspace(11) %ip
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds { ptr addrspace(10), i64 }, ptr %[[tape]], i32 0, i32 1
; CHECK-NEXT: store i64 %i, ptr %[[slot]]

; The reverse pass reloads the data pointer from the cached array.
; CHECK: define internal { double } @diffeinner(ptr addrspace(10) {{.*}}%m, double %x, double %differeturn, { ptr addrspace(10), i64 } %tapeArg)
; CHECK: %a = extractvalue { ptr addrspace(10), i64 } %tapeArg, 0
; CHECK-NEXT: %i = extractvalue { ptr addrspace(10), i64 } %tapeArg, 1
; CHECK-NEXT: %ap = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
; CHECK-NEXT: %data = load ptr addrspace(13), ptr addrspace(11) %ap
; CHECK-NEXT: %ep = getelementptr inbounds double, ptr addrspace(13) %data, i64 %i
; CHECK-NEXT: %y = load double, ptr addrspace(13) %ep
