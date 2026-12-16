; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S 2>&1 | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S 2>&1 | FileCheck %s

; Differentiating a wrapper with only constant inputs and a duplicated struct
; return where a non-inlined callee returns a freshly allocated pointer via
; sret must keep the sret slot and callee active so the callee allocates a
; distinct zero-initialized shadow buffer (with no MixedActivityError warning).

declare noalias ptr @malloc(i64)
declare { { ptr, float }, { ptr, float } } @__enzyme_fwddiff(...)

define internal void @make_struct(ptr noalias nocapture writeonly sret({ ptr, float }) %out, ptr nocapture readonly %x) noinline {
entry:
  %v = load float, ptr %x, align 4
  %buf = call noalias ptr @malloc(i64 4)
  %v2 = fmul float %v, %v
  store float %v2, ptr %buf, align 4
  store ptr %buf, ptr %out, align 8
  %fslot = getelementptr inbounds { ptr, float }, ptr %out, i64 0, i32 1
  %v3 = fmul float %v2, %v
  store float %v3, ptr %fslot, align 4
  ret void
}

define { ptr, float } @wrapper(ptr %x) {
entry:
  %innersret = alloca { ptr, float }, align 8
  call void @make_struct(ptr noalias nocapture writeonly sret({ ptr, float }) %innersret, ptr nocapture readonly %x)
  %p = load ptr, ptr %innersret, align 8
  %fslot = getelementptr inbounds { ptr, float }, ptr %innersret, i64 0, i32 1
  %f = load float, ptr %fslot, align 4
  %s0 = insertvalue { ptr, float } poison, ptr %p, 0
  %s1 = insertvalue { ptr, float } %s0, float %f, 1
  ret { ptr, float } %s1
}

define { { ptr, float }, { ptr, float } } @dwrapper(ptr %x) {
entry:
  %r = call { { ptr, float }, { ptr, float } } (...) @__enzyme_fwddiff(ptr @wrapper, metadata !"enzyme_primal_return", metadata !"enzyme_dup_return", metadata !"enzyme_const", ptr %x)
  ret { { ptr, float }, { ptr, float } } %r
}

; CHECK-NOT: Mismatched activity
; CHECK-LABEL: define internal { { ptr, float }, { ptr, float } } @fwddiffewrapper(ptr {{.*}}%x)
; CHECK: %"innersret'ipa" = alloca { ptr, float }, align 8
; CHECK: call void @fwddiffemake_struct(ptr {{.*}}%innersret, ptr {{.*}}%"innersret'ipa", ptr {{.*}}%x)
; CHECK: %"p'ipl" = load ptr, ptr %"innersret'ipa", align 8
; CHECK: %"s0'ipiv" = insertvalue { ptr, float } zeroinitializer, ptr %"p'ipl", 0
; CHECK-LABEL: define internal void @fwddiffemake_struct(ptr {{.*}}%out, ptr {{.*}}%"out'", ptr {{.*}}%x)
; CHECK: %buf = call noalias ptr @malloc(i64 4)
; CHECK: %[[SHADOW:.+]] = call noalias ptr @malloc(i64 4)
; CHECK: store float 0.000000e+00, ptr %[[SHADOW]], align 4
; CHECK: store ptr %[[SHADOW]], ptr %"out'", align 8
; CHECK: store float 0.000000e+00, ptr %"fslot'ipg", align 4
