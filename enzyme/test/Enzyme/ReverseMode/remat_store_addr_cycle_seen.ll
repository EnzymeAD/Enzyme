; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme,verify" -S | FileCheck %s; fi

; Reduced from Enzyme.jl's Turing integration test on Julia 1.10, which failed
; with "Illegal replace ficticious phi":
;   inner(x) = (a = Vector{Float64}(undef, 1); v = sub(x); a[1] = v; v + 1.0)
; called twice, so that inner is differentiated in split mode, with runtime
; activity.
;
; `@inner` allocates a temporary array (`%alloc`), loads its data pointer
; (`%dataptr`), stores the result of a call which cannot be recomputed (`%val`)
; through it, and never loads from the array. `!enzyme_active` stands in for
; the activity Enzyme.jl's array allocation has.
;
; Whether `%val` is needed in the reverse pass is asked first. That asks about
; `%dataptr`, which asks about `%alloc` (it is the address of a store into it),
; whose users lead back to `%dataptr`, still undecided at that point. `%alloc`
; must not be recorded as unneeded on that account: `%dataptr` then turns out
; needed by the runtime activity check of the store, and so is `%alloc`.
; Otherwise `%val` is not cached, while the reverse pass still recreates
; `%alloc` and replays the store of `%val` into it.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-unknown-linux-gnu"

@g = external global double

declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10)) #0

define internal fastcc double @sub(double %x) #1 {
entry:
  %gv = load double, ptr @g, align 8
  %r2 = fmul double %x, %gv
  ret double %r2
}

define internal fastcc double @inner(ptr %ptls, double %x) {
entry:
  %alloc = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}" ptr addrspace(10) @julia.gc_alloc_obj(ptr %ptls, i64 40, ptr addrspace(10) null), !enzyme_active !0
  %val = call fastcc double @sub(double %x)
  %cast = addrspacecast ptr addrspace(10) %alloc to ptr addrspace(11), !enzyme_active !0
  %dataptr = load ptr addrspace(13), ptr addrspace(11) %cast, align 8, !tbaa !1, !nonnull !0
  store double %val, ptr addrspace(13) %dataptr, align 8, !tbaa !2
  %res = fadd double %val, 1.0
  ret double %res
}

declare double @__enzyme_autodiff(...)

define double @outer(ptr %ptls, double %x) {
entry:
  %v1 = call fastcc double @inner(ptr %ptls, double %x)
  %v2 = call fastcc double @inner(ptr %ptls, double %v1)
  ret double %v2
}

define double @test(ptr %ptls, double %x) {
  %d = call double (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %ptls, double %x)
  ret double %d
}

attributes #0 = { allocsize(1) }
attributes #1 = { readonly nofree nosync willreturn }
!0 = !{}
!1 = !{!3, !3, i64 0, i64 1}
!2 = !{!4, !4, i64 0}
!3 = !{!"jtbaa_arrayptr", !5, i64 0}
!4 = !{!"jtbaa_arraybuf", !5, i64 0}
!5 = !{!"jtbaa"}

; CHECK-LABEL: define internal fastcc { { double, double }, double } @augmented_inner(
; CHECK: %[[SUB:.+]] = call fastcc { double, double } @augmented_sub(double %x)
; CHECK: %[[SUBTAPE:.+]] = extractvalue { double, double } %[[SUB]], 0
; CHECK: %[[TAPESLOT0:.+]] = getelementptr inbounds {{(nuw )?}}{ double, double }, ptr %[[TAPEALLOC:.+]], i32 0, i32 0
; CHECK: store double %[[SUBTAPE]], ptr %[[TAPESLOT0]], align 8
; CHECK: %[[VAL:.+]] = extractvalue { double, double } %[[SUB]], 1
; CHECK: %[[TAPESLOT1:.+]] = getelementptr inbounds {{(nuw )?}}{ double, double }, ptr %[[TAPEALLOC]], i32 0, i32 1
; CHECK: store double %[[VAL]], ptr %[[TAPESLOT1]], align 8

; CHECK-LABEL: define internal fastcc { double } @diffeinner{{.*}}({{.*}}{ double, double } %tapeArg)
; CHECK: %[[ALLOC:.+]] = call noalias nonnull {{.*}} ptr addrspace(10) @julia.gc_alloc_obj(ptr %ptls, i64 40, ptr addrspace(10) null){{.*}}, !enzyme_active
; CHECK: %[[TAPEVAL:.+]] = extractvalue { double, double } %tapeArg, 1
; CHECK: %[[CAST:.+]] = addrspacecast ptr addrspace(10) %[[ALLOC]] to ptr addrspace(11)
; CHECK: %[[DATAPTR:.+]] = load ptr addrspace(13), ptr addrspace(11) %[[CAST]], align 8
; CHECK: store double %[[TAPEVAL]], ptr addrspace(13) %[[DATAPTR]], align 8
