; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; gesv factors P A = L U and solves A X = B. After it, dA X is subtracted from
; dB, getrs solves dB := A^-1 dB, and the helper of getrf turns dA into the
; tangents of L and U.

declare void @dgesv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @zgesv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @"ejlstr$dgesv_64_$libblastrampoline"(ptr, ptr, i64, ptr, i64, i64, ptr, i64) "enzyme_math"="dgesv_64_"
declare void @cblas_dgesv(i32, i32, i32, ptr, i32, ptr, ptr, i32, ptr)
declare void @__enzyme_fwddiff(...)
declare void @__enzyme_fwdsplit(...)

define void @f_real(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  ret void
}

define void @active_both(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_A(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_B(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @const_both(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @vec_active(ptr %n, ptr %nrhs, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %ipiv, ptr %B, ptr %dB0, ptr %dB1, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB0, ptr %dB1, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @rtact_both(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_complex(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @zgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  ret void
}

define void @active_complex(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; Julia passes the matrices, the pivots and info as integers.
define void @f_julia(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  %Ai = ptrtoint ptr %A to i64
  %ipivi = ptrtoint ptr %ipiv to i64
  %Bi = ptrtoint ptr %B to i64
  %infoi = ptrtoint ptr %info to i64
  call void @"ejlstr$dgesv_64_$libblastrampoline"(ptr %n, ptr %nrhs, i64 %Ai, ptr %lda, i64 %ipivi, i64 %Bi, ptr %ldb, i64 %infoi)
  ret void
}

define void @active_julia(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_cblas(i32 %layout, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %B, i32 %ldb, ptr %info) {
entry:
  call void @cblas_dgesv(i32 %layout, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %B, i32 %ldb, ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %n, i32 %nrhs, ptr %A, ptr %dA, i32 %lda, ptr %ipiv, ptr %B, ptr %dB, i32 %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; In split mode, the factors, the pivots and the solution that are overwritten
; afterwards are copied for the pass that computes the tangent.
define void @f_overwrite(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  store double 1.000000e+00, ptr %A, align 8
  store i64 1, ptr %ipiv, align 8
  store double 1.000000e+00, ptr %B, align 8
  ret void
}

define void @split_overwrite(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @f_overwrite, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info, ptr %tape)
  ret void
}

; CHECK-LABEL: define void @active_both(
; CHECK: call void @[[BOTH:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_A(
; CHECK: call void @[[ACTA:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_B(
; CHECK: call void @[[ACTB:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @const_both(
; CHECK: call void @[[CONST:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @vec_active(
; CHECK: call void @[[VEC:fwddiffe2f_real[^ (]*]](
; CHECK-LABEL: define void @rtact_both(
; CHECK: call void @[[RT:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:fwddiffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](
; CHECK-LABEL: define void @split_overwrite(
; CHECK: call void @[[SPLIT:fwddiffef_overwrite[^ (]*]](

; Both A and B active. Newer versions of LLVM mark, in the calls of an inlined
; helper, the arguments that it only reads.
; CHECK: define internal void @[[BOTH]](ptr %n, ptr %nrhs, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK: call void @dgemv_64_(ptr %{{.+}}, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%n, ptr %{{.+}}, ptr {{(readonly )?}}%"A'", ptr {{(readonly )?}}%lda, ptr {{(readonly )?}}%B, ptr %{{.+}}, ptr %{{.+}}, ptr %"B'", ptr %{{.+}}, i64 1)
; CHECK: call void @dgemm_64_(ptr %{{.+}}, ptr %{{.+}}, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%nrhs, ptr {{(readonly )?}}%n, ptr %{{.+}}, ptr {{(readonly )?}}%"A'", ptr {{(readonly )?}}%lda, ptr {{(readonly )?}}%B, ptr {{(readonly )?}}%ldb, ptr %{{.+}}, ptr %"B'", ptr {{(readonly )?}}%ldb, i64 1, i64 1)
; CHECK: store i8 78, ptr %byref.constant.char.N, align 1
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.N, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NEXT:   ret void

; dB -= dA X: a gemv if there is a single right-hand side, and a gemm
; otherwise. Nothing is done without rows or right-hand sides.
; CHECK: define internal void @__enzyme_gesv_sub_b_d_64__p0_p0_p0_p0_p0_p0_p0_p0(ptr {{[^,]*}} %n, ptr {{[^,]*}} %nrhs, ptr {{[^,]*}} %U, ptr {{[^,]*}} %ldu, ptr {{[^,]*}} %X, ptr {{[^,]*}} %ldx, ptr noalias {{[^,]*}} %V, ptr {{[^,]*}} %ldv)
; CHECK: %[[SN:.+]] = load i64, ptr %n, align 4
; CHECK-NEXT:   %[[SNRHS:.+]] = load i64, ptr %nrhs, align 4
; CHECK-NEXT:   %[[NOROWS:.+]] = icmp sle i64 %[[SN]], 0
; CHECK-NEXT:   %[[NOCOLS:.+]] = icmp sle i64 %[[SNRHS]], 0
; CHECK-NEXT:   %[[EMPTY:.+]] = or i1 %[[NOROWS]], %[[NOCOLS]]
; CHECK-NEXT:   br i1 %[[EMPTY]], label %exit, label %work
; CHECK: work:
; CHECK-NEXT:   store i8 78, ptr %byref.trans.N, align 1
; CHECK-NEXT:   store double 1.000000e+00, ptr %byref.fp.one, align 8
; CHECK-NEXT:   store double -1.000000e+00, ptr %byref.fp.minus.one, align 8
; CHECK-NEXT:   %single.rhs = icmp eq i64 %[[SNRHS]], 1
; CHECK-NEXT:   br i1 %single.rhs, label %vector, label %matrix
; CHECK: vector:
; CHECK-NEXT:   store i64 1, ptr %byref.one, align 4
; CHECK-NEXT:   call void @dgemv_64_(ptr %byref.trans.N, ptr %n, ptr %n, ptr %byref.fp.minus.one, ptr %U, ptr %ldu, ptr %X, ptr %byref.one, ptr %byref.fp.one, ptr %V, ptr %byref.one, i64 1)
; CHECK-NEXT:   br label %exit
; CHECK: matrix:
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %n, ptr %nrhs, ptr %n, ptr %byref.fp.minus.one, ptr %U, ptr %ldu, ptr %X, ptr %ldx, ptr %byref.fp.one, ptr %V, ptr %ldv, i64 1, i64 1)
; CHECK-NEXT:   br label %exit

; Only A active: dA is turned into the tangents of the factors.
; CHECK: define internal void @[[ACTA]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NOT: @dgemv_64_
; CHECK-NOT: @dgetrs_64_
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NEXT:   ret void

; Only B active: the system is solved for dB.
; CHECK: define internal void @[[ACTB]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   store i8 78, ptr %byref.constant.char.N, align 1
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.N, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   ret void

; Neither active.
; CHECK: define internal void @[[CONST]](
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   ret void

; Each of the tangents of a batch is updated from its own dA.
; CHECK: define internal void @[[VEC]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   %[[DA0:.+]] = extractvalue [2 x ptr] %"A'", 0
; CHECK-NEXT:   %[[DB0:.+]] = extractvalue [2 x ptr] %"B'", 0
; CHECK: call void @dgemv_64_(ptr %{{.+}}, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%n, ptr %{{.+}}, ptr {{(readonly )?}}%[[DA0]], ptr {{(readonly )?}}%lda, ptr {{(readonly )?}}%B, ptr %{{.+}}, ptr %{{.+}}, ptr %[[DB0]], ptr %{{.+}}, i64 1)
; CHECK: call void @dgetrs_64_(ptr %{{.+}}, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %[[DB0]], ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %[[DA0]], ptr %lda)
; CHECK: %[[DA1:.+]] = extractvalue [2 x ptr] %"A'", 1
; CHECK-NEXT:   %[[DB1:.+]] = extractvalue [2 x ptr] %"B'", 1
; CHECK: call void @dgemv_64_(ptr %{{.+}}, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%n, ptr %{{.+}}, ptr {{(readonly )?}}%[[DA1]], ptr {{(readonly )?}}%lda, ptr {{(readonly )?}}%B, ptr %{{.+}}, ptr %{{.+}}, ptr %[[DB1]], ptr %{{.+}}, i64 1)
; CHECK: call void @dgetrs_64_(ptr %{{.+}}, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %[[DB1]], ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %[[DA1]], ptr %lda)

; With runtime activity, dA X is only subtracted if neither tangent is the
; argument itself, the system only solved if dB is not, and dA only turned
; into the tangents of the factors if it is not.
; CHECK: define internal void @[[RT]](ptr %n, ptr %nrhs, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   %rt.active.A = icmp ne ptr %"A'", %A
; CHECK-NEXT:   %rt.active.B = icmp ne ptr %"B'", %B
; CHECK-NEXT:   %[[RTAB:.+]] = and i1 %rt.active.A, %rt.active.B
; CHECK: br i1 %[[RTAB]], label %[[GO1:[^,]+]], label %[[END1:[^,]+]]
; CHECK: [[GO1]]:
; CHECK-NEXT:   call void @__enzyme_gesv_sub_b_d_64__p0_p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %nrhs, ptr %"A'", ptr %lda, ptr %B, ptr %ldb, ptr %"B'", ptr %ldb)
; CHECK-NEXT:   br label %[[END1]]
; CHECK: [[END1]]:
; CHECK-NEXT:   store i8 78, ptr %byref.constant.char.N, align 1
; CHECK-NEXT:   br i1 %rt.active.B, label %[[GO2:[^,]+]], label %[[END2:[^,]+]]
; CHECK: [[GO2]]:
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.N, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   br label %[[END2]]
; CHECK: [[END2]]:
; CHECK: br i1 %rt.active.A, label %[[GO3:[^,]+]], label %[[END3:[^,]+]]
; CHECK: [[GO3]]:
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NEXT:   br label %[[END3]]
; CHECK: [[END3]]:
; CHECK-NEXT:   ret void

; Complex matrices.
; CHECK: define internal void @[[CPLX]](
; CHECK: call void @zgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK: store i8 78, ptr %byref.constant.char.N, align 1
; CHECK-NEXT:   call void @zgetrs_64_(ptr %byref.constant.char.N, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_z_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK: define internal void @__enzyme_gesv_sub_b_z_64__p0_p0_p0_p0_p0_p0_p0_p0(
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.fp.one, align 16
; CHECK-NEXT:   store <2 x double> <double -1.000000e+00, double 0.000000e+00>, ptr %byref.fp.minus.one, align 16
; CHECK: call void @zgemv_64_(ptr %byref.trans.N, ptr %n, ptr %n, ptr %byref.fp.minus.one, ptr %U, ptr %ldu, ptr %X, ptr %byref.one, ptr %byref.fp.one, ptr %V, ptr %byref.one, i64 1)
; CHECK: call void @zgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %n, ptr %nrhs, ptr %n, ptr %byref.fp.minus.one, ptr %U, ptr %ldu, ptr %X, ptr %ldx, ptr %byref.fp.one, ptr %V, ptr %ldv, i64 1, i64 1)

; The routines of the library that Julia calls gesv from are called, with the
; matrices and the pivots passed as integers like Julia does.
; CHECK: define internal void @[[JL]](
; CHECK: store i8 78, ptr %byref.constant.char.N, align 1
; CHECK-NEXT:   call void @"ejlstr$dgetrs_64_$libblastrampoline"(ptr %byref.constant.char.N, ptr %n, ptr %nrhs, i64 %Ai, ptr %lda, i64 %ipivi, i64 %"Bi'ipc", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK: define internal void @__enzyme_gesv_sub_b_d_64__ejlstr_libblastrampoline_p0_p0_i64_p0_i64_p0_i64_p0(ptr {{[^,]*}} %n, ptr {{[^,]*}} %nrhs, i64 %U, ptr {{[^,]*}} %ldu, i64 %X, ptr {{[^,]*}} %ldx, i64 %V, ptr {{[^,]*}} %ldv)
; CHECK: call void @"ejlstr$dgemv_64_$libblastrampoline"(ptr %byref.trans.N, ptr %n, ptr %n, ptr %byref.fp.minus.one, i64 %U, ptr %ldu, i64 %X, ptr %byref.one, ptr %byref.fp.one, i64 %V, ptr %byref.one, i64 1)
; CHECK: call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.N, ptr %byref.trans.N, ptr %n, ptr %nrhs, ptr %n, ptr %byref.fp.minus.one, i64 %U, ptr %ldu, i64 %X, ptr %ldx, ptr %byref.fp.one, i64 %V, ptr %ldv, i64 1, i64 1)

; With the CBLAS interface the layout is passed on, and flags are enum values.
; The entries of a column are not contiguous in a row-major matrix, for which
; gemv is not called.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dgesv(i32 %layout, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %B, i32 %ldb, ptr %info)
; CHECK: call void @cblas_dgetrs(i32 %layout, i32 111, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %"B'", i32 %ldb, ptr %{{.+}})
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_cblas_d_i32_i32_i32_p0_i32_p0_p0_i32(i32 %layout, i32 %n, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %"A'", i32 %lda)
; CHECK: define internal void @__enzyme_gesv_sub_b_cblas_d_i32_i32_i32_p0_i32_p0_i32_p0_i32(i32 %layout, i32 %n, i32 %nrhs, ptr {{[^,]*}} %U, i32 %ldu, ptr {{[^,]*}} %X, i32 %ldx, ptr noalias {{[^,]*}} %V, i32 %ldv)
; CHECK: work:
; CHECK-NEXT:   %single.rhs = icmp eq i32 %nrhs, 1
; CHECK-NEXT:   %[[COLMAJOR:.+]] = icmp ne i32 %layout, 101
; CHECK-NEXT:   %[[VECTOR:.+]] = and i1 %single.rhs, %[[COLMAJOR]]
; CHECK-NEXT:   br i1 %[[VECTOR]], label %vector, label %matrix
; CHECK: vector:
; CHECK-NEXT:   call void @cblas_dgemv(i32 %layout, i32 111, i32 %n, i32 %n, double -1.000000e+00, ptr %U, i32 %ldu, ptr %X, i32 1, double 1.000000e+00, ptr %V, i32 1)
; CHECK-NEXT:   br label %exit
; CHECK: matrix:
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 111, i32 111, i32 %n, i32 %nrhs, i32 %n, double -1.000000e+00, ptr %U, i32 %ldu, ptr %X, i32 %ldx, double 1.000000e+00, ptr %V, i32 %ldv)
; CHECK-NEXT:   br label %exit

; In split mode the copies of the factors, the pivots and the solution are
; read with their contiguous leading dimension n.
; CHECK: define internal void @[[SPLIT]](
; CHECK: %tape.ext.A = extractvalue { i64, i64, i64, i64, ptr, ptr, ptr } %{{.+}}, 4
; CHECK-NEXT:   %tape.ext.ipiv = extractvalue { i64, i64, i64, i64, ptr, ptr, ptr } %{{.+}}, 5
; CHECK-NEXT:   %tape.ext.B = extractvalue { i64, i64, i64, i64, ptr, ptr, ptr } %{{.+}}, 6
; CHECK: call void @dgemm_64_(ptr %{{.+}}, ptr %{{.+}}, ptr {{(readonly )?}}%byref.n, ptr {{(readonly )?}}%byref.nrhs, ptr {{(readonly )?}}%byref.n, ptr %{{.+}}, ptr {{(readonly )?}}%"A'", ptr {{(readonly )?}}%byref.lda, ptr {{(readonly )?}}%tape.ext.B, ptr {{(readonly )?}}%byref.n, ptr %{{.+}}, ptr %"B'", ptr {{(readonly )?}}%byref.ldb, i64 1, i64 1)
; CHECK: call void @dgetrs_64_(ptr %byref.constant.char.N, ptr %byref.n, ptr %byref.nrhs, ptr %tape.ext.A, ptr %byref.n, ptr %tape.ext.ipiv, ptr %"B'", ptr %byref.ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %byref.n, ptr %byref.n, ptr %tape.ext.A, ptr %byref.n, ptr %tape.ext.ipiv, ptr %"A'", ptr %byref.lda)
