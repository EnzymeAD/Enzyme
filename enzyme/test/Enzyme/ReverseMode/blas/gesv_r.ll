; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; gesv factors P A = L U and solves A X = B. In the reverse pass, getrs solves
; dB := A^-T dB, the helper of getrf turns the adjoints of the factors, in dA,
; into that of A, and dB X^T is subtracted from it.

declare void @dgesv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @"ejlstr$dgesv_64_$libblastrampoline"(ptr, ptr, i64, ptr, i64, i64, ptr, i64) "enzyme_math"="dgesv_64_"
declare void @cblas_dgesv(i32, i32, i32, ptr, i32, ptr, ptr, i32, ptr)
declare void @__enzyme_autodiff(...)

define void @f_real(ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %ipiv, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  ret void
}

define void @active_both(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_A(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_B(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @const_both(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @rtact_both(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; The factors, pivots and solution are overwritten after the solve.
define void @f_overwrite(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  store double 1.000000e+00, ptr %A, align 8
  store i64 1, ptr %ipiv, align 8
  store double 2.000000e+00, ptr %B, align 8
  ret void
}

define void @active_ow(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; When only B is active, B is not copied even when overwritten.
define void @active_B_ow(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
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
  call void (...) @__enzyme_autodiff(ptr @f_julia, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_cblas(i32 %layout, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %B, i32 %ldb, ptr %info) {
entry:
  call void @cblas_dgesv(i32 %layout, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %B, i32 %ldb, ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %n, i32 %nrhs, ptr %A, ptr %dA, i32 %lda, ptr %ipiv, ptr %B, ptr %dB, i32 %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @active_both(
; CHECK: call void @[[BOTH:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_A(
; CHECK: call void @[[ACTA:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_B(
; CHECK: call void @[[ACTB:diffef_real[^ (]*]](
; CHECK-LABEL: define void @const_both(
; CHECK: call void @[[CONST:diffef_real[^ (]*]](
; CHECK-LABEL: define void @rtact_both(
; CHECK: call void @[[RT:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_ow(
; CHECK: call void @[[OW:diffef_overwrite[^ (]*]](
; CHECK-LABEL: define void @active_B_ow(
; CHECK: call void @[[OWB:diffef_overwrite[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:diffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:diffef_cblas[^ (]*]](

; Both A and B active, not overwritten: nothing is copied. Newer versions of
; LLVM mark, in the calls of an inlined helper, the arguments that it only
; reads.
; CHECK: define internal void @[[BOTH]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT:   store i64 1, ptr %byref.int.one, align 4
; CHECK-NEXT:   store i8 84, ptr %byref.constant.char.T, align 1
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.T, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK: call void @dger_64_(ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%n, ptr %{{.+}}, ptr {{(readonly )?}}%"B'", ptr %{{.+}}, ptr {{(readonly )?}}%B, ptr %{{.+}}, ptr %"A'", ptr {{(readonly )?}}%lda)
; CHECK: call void @dgemm_64_(ptr %{{.+}}, ptr %{{.+}}, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%nrhs, ptr %{{.+}}, ptr {{(readonly )?}}%"B'", ptr {{(readonly )?}}%ldb, ptr {{(readonly )?}}%B, ptr {{(readonly )?}}%ldb, ptr %{{.+}}, ptr %"A'", ptr {{(readonly )?}}%lda, i64 1, i64 1)

; dA -= dB X^T: a ger if there is a single right-hand side, and a gemm
; otherwise. Nothing is done without rows or right-hand sides.
; CHECK: define internal void @__enzyme_gesv_sub_a_d_64__p0_p0_p0_p0_p0_p0_p0_p0(ptr {{[^,]*}} %n, ptr {{[^,]*}} %nrhs, ptr {{[^,]*}} %U, ptr {{[^,]*}} %ldu, ptr {{[^,]*}} %X, ptr {{[^,]*}} %ldx, ptr noalias {{[^,]*}} %V, ptr {{[^,]*}} %ldv)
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
; CHECK-NEXT:   call void @dger_64_(ptr %n, ptr %n, ptr %byref.fp.minus.one, ptr %U, ptr %byref.one, ptr %X, ptr %byref.one, ptr %V, ptr %ldv)
; CHECK-NEXT:   br label %exit
; CHECK: matrix:
; CHECK-NEXT:   store i8 84, ptr %byref.trans.T, align 1
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.T, ptr %n, ptr %n, ptr %nrhs, ptr %byref.fp.minus.one, ptr %U, ptr %ldu, ptr %X, ptr %ldx, ptr %byref.fp.one, ptr %V, ptr %ldv, i64 1, i64 1)
; CHECK-NEXT:   br label %exit

; Only A active: the adjoints of the factors are turned into that of A.
; CHECK: define internal void @[[ACTA]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   br label %invertentry
; CHECK-NOT: @dgetrs_64_
; CHECK: call void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %n, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NOT: @dger_64_
; CHECK: ret void

; Only B active: the transposed system is solved.
; CHECK: define internal void @[[ACTB]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT:   store i64 1, ptr %byref.int.one, align 4
; CHECK-NEXT:   store i8 84, ptr %byref.constant.char.T, align 1
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.T, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   ret void

; Neither active: nothing in the reverse pass.
; CHECK: define internal void @[[CONST]](
; CHECK: call void @dgesv_64_(
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT:   ret void

; Runtime activity: the adjoints of A and B are each skipped if they are the
; argument itself, and dB X^T is only subtracted from dA if neither is.
; CHECK: define internal void @[[RT]](
; CHECK: %rt.tmp.inactive.A = icmp eq ptr %"A'", %A
; CHECK-NEXT:   %rt.tmp.inactive.B = icmp eq ptr %"B'", %B
; CHECK-NEXT:   call void @dgesv_64_(
; CHECK: invertentry:
; CHECK-NEXT:   store i64 1, ptr %byref.int.one, align 4
; CHECK-NEXT:   br i1 %rt.tmp.inactive.B, label %invertentry.B.done, label %invertentry.B.active
; CHECK: invertentry.B.active:
; CHECK-NEXT:   store i8 84, ptr %byref.constant.char.T, align 1
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.T, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   br label %invertentry.B.done
; CHECK: invertentry.B.done:
; CHECK-NEXT:   br i1 %rt.tmp.inactive.A, label %invertentry.A.done, label %invertentry.A.active
; CHECK: invertentry.A.active:
; CHECK: br i1 %rt.tmp.inactive.B, label %[[SKIP:invertentry.B.done[0-9]+]], label %[[SUB:invertentry.B.active[0-9]+]]
; CHECK: [[SUB]]:
; CHECK: call void @dger_64_(ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%n, ptr %{{.+}}, ptr {{(readonly )?}}%"B'", ptr %{{.+}}, ptr {{(readonly )?}}%B, ptr %{{.+}}, ptr %"A'", ptr {{(readonly )?}}%lda)
; CHECK: br label %[[SKIP]]
; CHECK: [[SKIP]]:
; CHECK-NEXT:   br label %invertentry.A.done
; CHECK: invertentry.A.done:
; CHECK-NEXT:   ret void

; Overwritten A, ipiv and B: the factors, the solution and the pivots are
; copied after the primal, along with the dimensions, and freed. The leading
; dimension of a copy is its number of rows.
; CHECK: define internal void @[[OW]](
; CHECK: call void @dgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   %avld.n = load i64, ptr %n, align 4
; CHECK-NEXT:   %avld.nrhs = load i64, ptr %nrhs, align 4
; CHECK-NEXT:   %avld.lda = load i64, ptr %lda, align 4
; CHECK-NEXT:   %avld.ldb = load i64, ptr %ldb, align 4
; CHECK: %[[CA:.+]] = tail call noalias nonnull ptr @malloc(
; CHECK: %[[CP:.+]] = tail call noalias nonnull ptr @malloc(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %[[CP]], ptr %ipiv,
; CHECK: %[[CB:.+]] = tail call noalias nonnull ptr @malloc(
; CHECK: store i64 %avld.n, ptr %byref.n, align 4
; CHECK-NEXT:   store i64 %avld.nrhs, ptr %byref.nrhs, align 4
; CHECK-NEXT:   store i64 %avld.lda, ptr %byref.lda, align 4
; CHECK-NEXT:   store i64 %avld.ldb, ptr %byref.ldb, align 4
; CHECK-NEXT:   store i64 1, ptr %byref.int.one, align 4
; CHECK-NEXT:   store i8 84, ptr %byref.constant.char.T, align 1
; CHECK-NEXT:   call void @dgetrs_64_(ptr %byref.constant.char.T, ptr %byref.n, ptr %byref.nrhs, ptr %[[CA]], ptr %byref.n, ptr %[[CP]], ptr %"B'", ptr %byref.ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   call void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %byref.n, ptr %byref.n, ptr %[[CA]], ptr %byref.n, ptr %[[CP]], ptr %"A'", ptr %byref.lda)
; CHECK: call void @dger_64_(ptr {{(readonly )?}}%byref.n, ptr {{(readonly )?}}%byref.n, ptr %{{.+}}, ptr {{(readonly )?}}%"B'", ptr %{{.+}}, ptr {{(readonly )?}}%[[CB]], ptr %{{.+}}, ptr %"A'", ptr {{(readonly )?}}%byref.lda)
; CHECK: call void @dgemm_64_(ptr %{{.+}}, ptr %{{.+}}, ptr {{(readonly )?}}%byref.n, ptr {{(readonly )?}}%byref.n, ptr {{(readonly )?}}%byref.nrhs, ptr %{{.+}}, ptr {{(readonly )?}}%"B'", ptr {{(readonly )?}}%byref.ldb, ptr {{(readonly )?}}%[[CB]], ptr {{(readonly )?}}%byref.n, ptr %{{.+}}, ptr %"A'", ptr {{(readonly )?}}%byref.lda, i64 1, i64 1)
; CHECK: tail call void @free(ptr nonnull %[[CA]])
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[CP]])
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[CB]])
; CHECK-NEXT:   ret void

; Only B active when overwritten: the factors and the pivots are copied, the
; solution is not.
; CHECK: define internal void @[[OWB]](
; CHECK: call void @dgesv_64_(
; CHECK: %[[BA:.+]] = tail call noalias nonnull ptr @malloc(
; CHECK: %[[BP:.+]] = tail call noalias nonnull ptr @malloc(
; CHECK-NOT: @malloc(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %[[BP]], ptr %ipiv,
; CHECK-NOT: @malloc(
; CHECK: call void @dgetrs_64_(ptr %byref.constant.char.T, ptr %byref.n, ptr %byref.nrhs, ptr %[[BA]], ptr %byref.n, ptr %[[BP]], ptr %"B'", ptr %byref.ldb, ptr %{{.+}}, i64 1)
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[BA]])
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[BP]])
; CHECK-NEXT:   ret void

; The routines of the library that Julia calls gesv from are called, with the
; matrices and the pivots passed as integers like Julia does.
; CHECK: define internal void @[[JL]](
; CHECK: call void @"ejlstr$dgetrs_64_$libblastrampoline"(ptr %byref.constant.char.T, ptr %n, ptr %nrhs, i64 %Ai, ptr %lda, i64 %ipivi, i64 %"Bi'ipc", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK: define internal void @__enzyme_gesv_sub_a_d_64__ejlstr_libblastrampoline_p0_p0_i64_p0_i64_p0_i64_p0(ptr {{[^,]*}} %n, ptr {{[^,]*}} %nrhs, i64 %U, ptr {{[^,]*}} %ldu, i64 %X, ptr {{[^,]*}} %ldx, i64 %V, ptr {{[^,]*}} %ldv)
; CHECK: call void @"ejlstr$dger_64_$libblastrampoline"(ptr %n, ptr %n, ptr %byref.fp.minus.one, i64 %U, ptr %byref.one, i64 %X, ptr %byref.one, i64 %V, ptr %ldv)
; CHECK: call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.N, ptr %byref.trans.T, ptr %n, ptr %n, ptr %nrhs, ptr %byref.fp.minus.one, i64 %U, ptr %ldu, i64 %X, ptr %ldx, ptr %byref.fp.one, i64 %V, ptr %ldv, i64 1, i64 1)

; With the CBLAS interface the layout is passed on, and flags are enum values.
; The entries of a column are not contiguous in a row-major matrix, for which
; ger is not called.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dgesv(i32 %layout, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %B, i32 %ldb, ptr %info)
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT:   call void @cblas_dgetrs(i32 %layout, i32 112, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %ipiv, ptr %"B'", i32 %ldb, ptr %{{.+}})
; CHECK: define internal void @__enzyme_gesv_sub_a_cblas_d_i32_i32_i32_p0_i32_p0_i32_p0_i32(i32 %layout, i32 %n, i32 %nrhs, ptr {{[^,]*}} %U, i32 %ldu, ptr {{[^,]*}} %X, i32 %ldx, ptr noalias {{[^,]*}} %V, i32 %ldv)
; CHECK: work:
; CHECK-NEXT:   %single.rhs = icmp eq i32 %nrhs, 1
; CHECK-NEXT:   %[[COLMAJOR:.+]] = icmp ne i32 %layout, 101
; CHECK-NEXT:   %[[VECTOR:.+]] = and i1 %single.rhs, %[[COLMAJOR]]
; CHECK-NEXT:   br i1 %[[VECTOR]], label %vector, label %matrix
; CHECK: vector:
; CHECK-NEXT:   call void @cblas_dger(i32 %layout, i32 %n, i32 %n, double -1.000000e+00, ptr %U, i32 1, ptr %X, i32 1, ptr %V, i32 %ldv)
; CHECK-NEXT:   br label %exit
; CHECK: matrix:
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 111, i32 112, i32 %n, i32 %n, i32 %nrhs, double -1.000000e+00, ptr %U, i32 %ldu, ptr %X, i32 %ldx, double 1.000000e+00, ptr %V, i32 %ldv)
; CHECK-NEXT:   br label %exit
