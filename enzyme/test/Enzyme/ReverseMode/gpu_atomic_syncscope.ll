; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -mtriple=nvptx64-nvidia-cuda -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s --check-prefix=DEVICE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -mtriple=nvptx-nvidia-cuda -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s --check-prefix=DEVICE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -mtriple=amdgcn-amd-amdhsa -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s --check-prefix=AGENT; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -mtriple=x86_64-unknown-linux-gnu -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s --check-prefix=CPU; fi

; GPU reverse-mode adjoint accumulations should use device-level atomic
; synchronization scopes ("device" on NVPTX/Metal/SPIR-V, "agent" on AMDGPU)
; rather than system scope, which is unsupported on GPUs without host-native
; atomics (e.g. NVPTX before sm_60 or Pascal GPUs on Windows/WDDM). CPU targets
; keep the default system scope.

%struct.ident_t = type { i32, i32, i32, i32, ptr }

@loc_str = private unnamed_addr constant [23 x i8] c";unknown;unknown;0;0;;\00", align 1
@loc = private unnamed_addr constant %struct.ident_t { i32 0, i32 2, i32 0, i32 0, ptr @loc_str }, align 8

declare void @__enzyme_autodiff(...)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
declare !callback !4 void @__kmpc_fork_call(ptr, i32, ptr, ...)

define void @scalar_sq(ptr %x, ptr %y) {
entry:
  %v = load float, ptr %x, align 4
  %sq = fmul float %v, %v
  store float %sq, ptr %y, align 4
  ret void
}

define void @vec_load(ptr %x, ptr %y) {
entry:
  %v = load <2 x float>, ptr %x, align 8
  %sq = fmul <2 x float> %v, %v
  store <2 x float> %sq, ptr %y, align 8
  ret void
}

define void @copy_floats(ptr %src, ptr %dst, i64 %n) {
entry:
  %bytes = shl i64 %n, 2
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %dst, ptr align 4 %src, i64 %bytes, i1 false), !tbaa !0
  ret void
}

define internal void @omp_body(ptr noalias nocapture readonly %.global_tid., ptr noalias nocapture readnone %.bound_tid., ptr noalias nocapture readonly %x, ptr noalias nocapture %y) {
entry:
  %v = load float, ptr %x, align 4
  %sq = fmul float %v, %v
  store float %sq, ptr %y, align 4
  ret void
}

define void @omp_driver(ptr %x, ptr %y) {
entry:
  call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr nonnull @loc, i32 2, ptr @omp_body, ptr %x, ptr %y)
  ret void
}

define void @test_scalar(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @scalar_sq, ptr %x, ptr %dx, ptr %y, ptr %dy)
  ret void
}

define void @test_vec(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @vec_load, ptr %x, ptr %dx, ptr %y, ptr %dy)
  ret void
}

define void @test_memcpy(ptr %src, ptr %dsrc, ptr %dst, ptr %ddst, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @copy_floats, ptr %src, ptr %dsrc, ptr %dst, ptr %ddst, i64 %n)
  ret void
}

define void @test_omp(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @omp_driver, ptr %x, ptr %dx, ptr %y, ptr %dy)
  ret void
}

!0 = !{!1, !1, i64 0}
!1 = !{!"float", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!4 = !{!5}
!5 = !{i64 2, i64 -1, i64 -1, i1 true}

; DEVICE-LABEL: define internal void @diffescalar_sq(
; DEVICE: atomicrmw fadd ptr %"x'", float %{{.+}} syncscope("device") monotonic, align 4
; DEVICE-LABEL: define internal void @diffevec_load(
; DEVICE: atomicrmw fadd ptr %{{.+}}, float %{{.+}} syncscope("device") monotonic
; DEVICE: atomicrmw fadd ptr %{{.+}}, float %{{.+}} syncscope("device") monotonic
; DEVICE-LABEL: define internal void @diffecopy_floats(
; DEVICE: atomicrmw fadd ptr %{{.+}}, float %{{.+}} syncscope("device") monotonic, align 4
; DEVICE-LABEL: define internal void @__enzyme_memcpyadd_floatda4sa4_atomic(
; DEVICE: atomicrmw fadd ptr %src.i, float %dst.i.l syncscope("device") monotonic, align 4

; AGENT-LABEL: define internal void @diffescalar_sq(
; AGENT: atomicrmw fadd ptr %"x'", float %{{.+}} syncscope("agent") monotonic, align 4
; AGENT-LABEL: define internal void @diffevec_load(
; AGENT: atomicrmw fadd ptr %{{.+}}, float %{{.+}} syncscope("agent") monotonic
; AGENT: atomicrmw fadd ptr %{{.+}}, float %{{.+}} syncscope("agent") monotonic
; AGENT-LABEL: define internal void @diffecopy_floats(
; AGENT: atomicrmw fadd ptr %{{.+}}, float %{{.+}} syncscope("agent") monotonic, align 4
; AGENT-LABEL: define internal void @__enzyme_memcpyadd_floatda4sa4_atomic(
; AGENT: atomicrmw fadd ptr %src.i, float %dst.i.l syncscope("agent") monotonic, align 4

; CPU-LABEL: define internal void @diffeomp_body(
; CPU: atomicrmw fadd ptr %"x'", float %{{.+}} monotonic, align 4
