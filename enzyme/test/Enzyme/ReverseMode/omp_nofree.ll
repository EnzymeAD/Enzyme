; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s

; Verify that enzyme_nofree propagates through OpenMP outlined callees.

%struct.ident_t = type { i32, i32, i32, i32, ptr }
@str = private unnamed_addr constant [23 x i8] c";unknown;unknown;0;0;;\00", align 1
@anon = private unnamed_addr constant %struct.ident_t { i32 0, i32 66, i32 0, i32 22, ptr @str }, align 8

declare void @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @__kmpc_fork_call(ptr, i32, ptr, ...)

define void @square(ptr %w, i32 %n) noinline {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %idx = zext i32 %i to i64
  %p = getelementptr inbounds double, ptr %w, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %inc = add nuw nsw i32 %i, 1
  %cmp = icmp eq i32 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

define internal void @outlined(ptr noalias %gtid, ptr noalias %btid, i32 %n, ptr %w) {
entry:
  call void @square(ptr %w, i32 %n)
  ret void
}

define void @f_omp(ptr %w, i32 %n) {
entry:
  call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr nonnull @anon, i32 2, ptr @outlined, i32 %n, ptr %w)
  ret void
}

define void @test_omp(ptr %w, ptr %dw, i32 %n) {
entry:
  %tape = alloca ptr, align 8
  call void (...) @__enzyme_augmentfwd(ptr @f_omp, metadata !"enzyme_dup", ptr %w, ptr %dw, i32 %n, metadata !"enzyme_tape", ptr %tape)
  call void (...) @__enzyme_reverse(ptr @f_omp, metadata !"enzyme_dup", ptr %w, ptr %dw, i32 %n, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %tape)
  call void (...) @__enzyme_reverse(ptr @f_omp, metadata !"enzyme_dup", ptr %w, ptr %dw, i32 %n, metadata !"enzyme_tape", ptr %tape)
  ret void
}

; CHECK-LABEL: define void @test_omp(
; CHECK:   call void @[[OMP_NF:diffef_omp[^(\s]*]](
; CHECK:   call void @[[OMP_FREE:diffef_omp[^(\s]*]](

; CHECK: define internal void @[[OMP_NF]](
; CHECK-NOT: @free(
; CHECK:   call void (ptr, i32, ptr, ...) @__kmpc_fork_call({{.*}}, ptr @[[OUT_NF:diffeoutlined[^,\s)]*]]
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[OUT_NF]](
; CHECK-NOT: @free(
; CHECK:   call void @[[OMPSQ_NF:diffesquare[^(\s]*]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[OMPSQ_NF]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[OMP_FREE]](
; CHECK:   call void @free(
; CHECK:   call void (ptr, i32, ptr, ...) @__kmpc_fork_call({{.*}}, ptr @[[OUT_FREE:diffeoutlined[^,\s)]*]]
; CHECK:   call void @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[OUT_FREE]](
; CHECK:   call void @[[OMPSQ_FREE:diffesquare[^(\s]*]](
; CHECK: {{^}$}}

; CHECK: define internal void @[[OMPSQ_FREE]](
; CHECK:   call void @free(
; CHECK: {{^}$}}
