; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; Regression test for Enzyme.jl issue #4187:
; In DiffeGradientUtils::addToInvertedPtrDiffe, a wide load covering both Float
; and Anything bytes (e.g. a Float32 followed by 4 bytes of struct padding) must
; keep the known Float segment rather than letting ConcreteType::checkedOrIn
; overwrite Float with Anything, and must not infinite-loop when [-1]:Float
; coexists with explicit [k]:Anything entries in the TypeTree.

declare void @__enzyme_autodiff(...)

define void @copy_with_md_rt(ptr nocapture readonly align 8 "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Anything, [-1,5]:Anything, [-1,6]:Anything, [-1,7]:Anything}" %src, ptr nocapture writeonly align 8 "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Anything, [-1,5]:Anything, [-1,6]:Anything, [-1,7]:Anything}" %dst) {
entry:
  %v = load i64, ptr %src, align 8, !enzyme_type !0
  store i64 %v, ptr %dst, align 8
  ret void
}

define void @copy_no_md(ptr nocapture readonly align 8 "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Anything, [-1,5]:Anything, [-1,6]:Anything, [-1,7]:Anything}" %src, ptr nocapture writeonly align 8 "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Anything, [-1,5]:Anything, [-1,6]:Anything, [-1,7]:Anything}" %dst) {
entry:
  %v = load i64, ptr %src, align 8
  store i64 %v, ptr %dst, align 8
  ret void
}

define void @copy_pad_first_md(ptr nocapture readonly align 8 "enzyme_type"="{[-1]:Pointer, [-1,0]:Anything, [-1,1]:Anything, [-1,2]:Anything, [-1,3]:Anything, [-1,4]:Float@float}" %src, ptr nocapture writeonly align 8 "enzyme_type"="{[-1]:Pointer, [-1,0]:Anything, [-1,1]:Anything, [-1,2]:Anything, [-1,3]:Anything, [-1,4]:Float@float}" %dst) {
entry:
  %v = load i64, ptr %src, align 8, !enzyme_type !0
  store i64 %v, ptr %dst, align 8
  ret void
}

define void @caller(ptr %src, ptr %dsrc, ptr %dst, ptr %ddst) {
entry:
  call void (...) @__enzyme_autodiff(ptr @copy_with_md_rt, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  call void (...) @__enzyme_autodiff(ptr @copy_no_md, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  call void (...) @__enzyme_autodiff(ptr @copy_pad_first_md, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  ret void
}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Float@float"}

; CHECK-LABEL: define internal void @diffecopy_with_md_rt(
; CHECK: invertentry:
; CHECK: icmp ne ptr %dst, %"dst'"
; CHECK: invertentry_amerge:
; CHECK: store [4 x i8] zeroinitializer, ptr %"v'de"
; CHECK: icmp ne ptr %src, %"src'"
; CHECK: invertentry_amerge_active:
; CHECK: %[[CL1:.+]] = load float, ptr %cast.alloca
; CHECK: %[[SL1:.+]] = load float, ptr %"src'"
; CHECK: %[[SA1:.+]] = fadd fast float %[[SL1]], %[[CL1]]
; CHECK: store float %[[SA1]], ptr %"src'"

; CHECK-LABEL: define internal void @diffecopy_no_md(
; CHECK: invertentry:
; CHECK: store [4 x i8] zeroinitializer, ptr %"v'de"
; CHECK: %[[CL2:.+]] = load float, ptr %cast.alloca
; CHECK: %[[SL2:.+]] = load float, ptr %"src'"
; CHECK: %[[SA2:.+]] = fadd fast float %[[SL2]], %[[CL2]]
; CHECK: store float %[[SA2]], ptr %"src'"

; CHECK-LABEL: define internal void @diffecopy_pad_first_md(
; CHECK: invertentry:
; CHECK: %[[VZ3:.+]] = getelementptr inbounds{{.*}} i8, ptr %"v'de", i64 4
; CHECK-NEXT: store [4 x i8] zeroinitializer, ptr %[[VZ3]]
; CHECK: %[[SG3:.+]] = getelementptr inbounds{{.*}} i8, ptr %"src'", i64 4
; CHECK: %[[GL3:.+]] = load float, ptr %gep.ptr
; CHECK: %[[SL3:.+]] = load float, ptr %[[SG3]]
; CHECK: %[[SA3:.+]] = fadd fast float %[[SL3]], %[[GL3]]
; CHECK: store float %[[SA3]], ptr %[[SG3]]
