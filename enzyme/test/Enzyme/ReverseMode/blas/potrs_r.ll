; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dpotrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_dpotrs(i32, i32, i32, i32, ptr, i32, ptr, i32, ptr)
declare void @__enzyme_autodiff(...)

define void @f(ptr noalias %uplo, ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @f_ow(ptr noalias %uplo, ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  store double 0.0, ptr %B, align 8
  store i8 85, ptr %uplo, align 1
  ret void
}

define void @active_AB(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_B_only(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_ow(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_ow, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_rt(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @active_AB(
; CHECK: call void @[[AB:diffef[^ (]*]](

; CHECK-LABEL: define void @active_B_only(
; CHECK: call void @[[BONLY:diffef[^ (]*]](

; CHECK-LABEL: define void @active_ow(
; CHECK: call void @[[OW:diffef_ow[^ (]*]](

; CHECK-LABEL: define void @active_rt(
; CHECK: call void @[[RT:diffef[^ (]*]](

; Active A + B (no overwrite): no pre-primal cache of B, no trailing dpotrs_64_.
; CHECK: define internal void @[[AB]](
; CHECK-NOT: @malloc(
; CHECK: call void @dpotrs_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: call void @dtrsm_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: call void @dsyr2k_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: call void @dtrsv_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: call void @dtrmv_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: call void @dtrmm_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: ret void

; Active B only: single-RHS trsv fast path and multi-RHS dpotrs_64_.
; CHECK: define internal void @[[BONLY]](
; CHECK-NOT: dsyr2k_64_
; CHECK-NOT: dtrsm_64_
; CHECK: call void @dpotrs_64_(
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dpotrs_64_(
; CHECK: ret void

; Overwritten B and uplo: cached AFTER primal dpotrs_64_.
; CHECK: define internal void @[[OW]](
; CHECK: call void @dpotrs_64_(
; CHECK: %avld.uplo = load i8, ptr %uplo
; CHECK: %[[cacheB:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: store double 0.000000e+00, ptr %B
; CHECK: store i8 85, ptr %uplo
; CHECK: ret void

; Runtime activity: PotrsRev guarded by rt.inactive.A; standalone dpotrs_64_ guarded by rt.skip.B.
; CHECK: define internal void @[[RT]](
; CHECK: %rt.inactive.A = or i1
; CHECK: br i1 %rt.inactive.A,
; CHECK: call void @dsyr2k_64_(
; CHECK: %rt.skip.B = or i1 %rt.inactive.B,
; CHECK: br i1 %rt.skip.B,
; CHECK: call void @dpotrs_64_(
