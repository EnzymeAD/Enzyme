; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; getrs has no derivative rule of its own: its calls in the function that is
; differentiated are redirected to a function that calls the row interchanges
; and the triangular solves it consists of, which is differentiated instead.

declare void @dgetrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @zgetrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @"ejlstr$dgetrs_64_$libblastrampoline"(ptr, ptr, ptr, i64, ptr, i64, i64, ptr, i64, i64) "enzyme_math"="dgetrs_64_"
declare i32 @sgetrs_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare !enzyme_derivative !0 void @dgetrs_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @custom_getrs(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @cgetrs_(i8, i32, i32, ptr, i32, ptr, ptr, i32, ptr)
declare void @__enzyme_fwddiff(...)
declare i32 @__gxx_personality_v0(...)

define void @f_real(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @const_AB(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_B(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_AB(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_complex(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @zgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @active_complex(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; Julia passes the matrices, the pivots and info as integers, and keeps the
; arrays alive with an operand bundle.
define void @f_julia(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  %Ai = ptrtoint ptr %A to i64
  %ipivi = ptrtoint ptr %ipiv to i64
  %Bi = ptrtoint ptr %B to i64
  %infoi = ptrtoint ptr %info to i64
  call void @"ejlstr$dgetrs_64_$libblastrampoline"(ptr %trans, ptr %n, ptr %nrhs, i64 %Ai, ptr %lda, i64 %ipivi, i64 %Bi, ptr %ldb, i64 %infoi, i64 1) [ "jl_roots"(ptr %A, ptr %ipiv, ptr %B) ]
  ret void
}

define void @active_julia(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; A caller that has something to clean up invokes getrs.
define void @f_invoke(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) personality ptr @__gxx_personality_v0 {
entry:
  invoke void @dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1)
          to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  resume { ptr, i32 } %lp
}

define void @active_invoke(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_invoke, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; f2c declares the routine as returning a status, which is always zero, and
; passes no length of trans.
define i32 @f_status(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  %status = call i32 @sgetrs_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  ret i32 %status
}

define void @active_status(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_status, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; A call that is marked inactive is not redirected.
define void @f_inactive(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1) "enzyme_inactive"
  ret void
}

define void @active_inactive(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_inactive, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; Neither is a call to a routine that a derivative is registered for.
define void @f_custom(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgetrs_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  ret void
}

define void @active_custom(ptr %trans, ptr %dtrans, ptr %n, ptr %dn, ptr %nrhs, ptr %dnrhs, ptr %A, ptr %dA, ptr %lda, ptr %dlda, ptr %ipiv, ptr %dipiv, ptr %B, ptr %dB, ptr %ldb, ptr %dldb, ptr %info, ptr %dinfo) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_custom, ptr %trans, ptr %dtrans, ptr %n, ptr %dn, ptr %nrhs, ptr %dnrhs, ptr %A, ptr %dA, ptr %lda, ptr %dlda, ptr %ipiv, ptr %dipiv, ptr %B, ptr %dB, ptr %ldb, ptr %dldb, ptr %info, ptr %dinfo)
  ret void
}

; A function that has the name of getrs but takes its flag and its sizes by
; value is not the LAPACK routine.
define void @f_by_value(ptr %A, ptr %ipiv, ptr %B, ptr %info) {
entry:
  call void @cgetrs_(i8 78, i32 3, i32 1, ptr %A, i32 3, ptr %ipiv, ptr %B, i32 3, ptr %info)
  ret void
}

define void @const_by_value(ptr %A, ptr %ipiv, ptr %B, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_by_value, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %info)
  ret void
}

!0 = !{ptr @custom_getrs}

; The constants that the calls take by reference.
; CHECK-DAG: @getrs.L = private unnamed_addr constant i8 76
; CHECK-DAG: @getrs.U = private unnamed_addr constant i8 85
; CHECK-DAG: @getrs.N = private unnamed_addr constant i8 78
; CHECK-DAG: @getrs.one = private unnamed_addr constant i64 1
; CHECK-DAG: @getrs.minus.one = private unnamed_addr constant i64 -1
; CHECK-DAG: @getrs.fp.one = private unnamed_addr constant double 1.000000e+00
; CHECK-DAG: @getrs.fp.one{{.*}} = private unnamed_addr constant <2 x double> <double 1.000000e+00, double 0.000000e+00>

; The function that is not differentiated is unchanged.
; CHECK-LABEL: define void @f_real(
; CHECK: call void @dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1)

; CHECK-LABEL: define void @const_AB(
; CHECK: call void @[[CONST:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_B(
; CHECK: call void @[[ACTB:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_AB(
; CHECK: call void @[[ACTAB:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:fwddiffef_julia[^ (]*]](

; The function that the calls to getrs are redirected to. B and info, which
; are written to, do not overlap the other arguments, only A and B can be
; active, and info points to an integer. The rows are interchanged before the solves, with L and then U,
; unless the system is transposed: then the solves are with U and then L, and
; the rows are interchanged back after them. A single right-hand side is
; solved for with trsv, and several with trsm.
; CHECK: define internal void @__enzyme_lowered_dgetrs_64_(ptr [[RO:[a-z() ]*readonly]] "enzyme_inactive" %trans, ptr [[RO]] "enzyme_inactive" %n, ptr [[RO]] "enzyme_inactive" %nrhs, ptr [[RO]] %A, ptr [[RO]] "enzyme_inactive" %lda, ptr [[RO]] "enzyme_inactive" %ipiv, ptr noalias {{[a-z()]+}} %B, ptr [[RO]] "enzyme_inactive" %ldb, ptr noalias {{[a-z()]+}} writeonly "enzyme_inactive" "enzyme_type"="{[-1]:Pointer, [-1,-1]:Integer}" %info) #[[LOWERED:[0-9]+]]
; CHECK-NEXT: entry:
; CHECK-NEXT:   %loaded.trans = load i8, ptr %trans, align 1
; CHECK-NEXT:   %[[ISN:.+]] = icmp eq i8 %loaded.trans, 78
; CHECK-NEXT:   %[[ISn:.+]] = icmp eq i8 %loaded.trans, 110
; CHECK-NEXT:   %[[NORMAL:.+]] = or i1 %[[ISn]], %[[ISN]]
; CHECK-NEXT:   %[[UPLO1:.+]] = select i1 %[[NORMAL]], ptr @getrs.L, ptr @getrs.U
; CHECK-NEXT:   %[[UPLO2:.+]] = select i1 %[[NORMAL]], ptr @getrs.U, ptr @getrs.L
; CHECK-NEXT:   %[[DIAG1:.+]] = select i1 %[[NORMAL]], ptr @getrs.U, ptr @getrs.N
; CHECK-NEXT:   %[[DIAG2:.+]] = select i1 %[[NORMAL]], ptr @getrs.N, ptr @getrs.U
; CHECK-NEXT:   %[[NRHS:.+]] = load i64, ptr %nrhs, align 4
; CHECK-NEXT:   %single.rhs = icmp eq i64 %[[NRHS]], 1
; CHECK-NEXT:   br i1 %[[NORMAL]], label %interchange, label %interchange.end

; CHECK: interchange:
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.one)
; CHECK-NEXT:   br label %interchange.end

; CHECK: interchange.end:
; CHECK-NEXT:   br i1 %single.rhs, label %vector, label %matrix

; CHECK: vector:
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK-NEXT:   br label %solved

; CHECK: matrix:
; CHECK-NEXT:   call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   br label %solved

; CHECK: solved:
; CHECK-NEXT:   %[[TRANSPOSED:.+]] = xor i1 %[[NORMAL]], true
; CHECK-NEXT:   br i1 %[[TRANSPOSED]], label %interchange.back, label %interchange.back.end

; CHECK: interchange.back:
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.minus.one)
; CHECK-NEXT:   br label %interchange.back.end

; CHECK: interchange.back.end:
; CHECK-NEXT:   store i64 0, ptr %info, align 4
; CHECK-NEXT:   ret void

; Nothing is differentiated if neither the factors nor the right-hand side are
; active.
; CHECK: define internal void @[[CONST]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @__enzyme_lowered_dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT:   ret void

; CHECK: define internal void @[[ACTB]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @[[LOWB:fwddiffe__enzyme_lowered_dgetrs_64_[^ (]*]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT:   ret void

; The tangent of the right-hand side goes through the same operations.
; CHECK: define internal void @[[LOWB]](
; CHECK: interchange:
; CHECK: call void @dlaswp_64_(ptr %nrhs, ptr %"B'", ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.one)
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.one)
; CHECK: vector:
; CHECK: call void @dtrsv_64_(ptr %[[UPLO1:.+]], ptr %trans, ptr %[[DIAG1:.+]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsv_64_(ptr %[[UPLO2:.+]], ptr %trans, ptr %[[DIAG2:.+]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: matrix:
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dlaswp_64_(ptr %nrhs, ptr %"B'", ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.minus.one)
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.minus.one)
; CHECK: store i64 0, ptr %info, align 4
; CHECK-NEXT:   ret void

; CHECK: define internal void @[[ACTAB]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @[[LOWAB:fwddiffe__enzyme_lowered_dgetrs_64_[^ (]*]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT:   ret void

; With active factors, each solve also subtracts the product of the tangent
; of its factor and its solution.
; CHECK: define internal void @[[LOWAB]](
; CHECK: vector:
; CHECK: call void @dtrsv_64_(ptr %[[UPLO1:.+]], ptr %trans, ptr %[[DIAG1:.+]], ptr %n, ptr %A, ptr %lda, ptr %B,
; CHECK: call void @dtrmv_64_(ptr %[[UPLO1]], ptr %trans,
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsv_64_(ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %A, ptr %lda, ptr %"B'",
; CHECK: call void @dtrsv_64_(ptr %[[UPLO2:.+]], ptr %trans, ptr %[[DIAG2:.+]], ptr %n, ptr %A, ptr %lda, ptr %B,
; CHECK: call void @dtrmv_64_(ptr %[[UPLO2]], ptr %trans,
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsv_64_(ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %A, ptr %lda, ptr %"B'",
; CHECK: matrix:
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb,
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb,
; CHECK: store i64 0, ptr %info, align 4
; CHECK-NEXT:   ret void

; CHECK: define internal void @__enzyme_lowered_zgetrs_64_(
; CHECK: call void @zlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb,
; CHECK: call void @ztrsv_64_(ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %A, ptr %lda, ptr %B,
; CHECK: call void @ztrsm_64_(ptr @{{.+}}, ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %nrhs, ptr @getrs.fp.one{{[^,]*}}, ptr %A, ptr %lda, ptr %B, ptr %ldb,

; CHECK: define internal void @[[CPLX]](
; CHECK: call void @[[LOWZ:fwddiffe__enzyme_lowered_zgetrs_64_[^ (]*]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)

; CHECK: define internal void @[[LOWZ]](
; CHECK: call void @zlaswp_64_(ptr %nrhs, ptr %"B'", ptr %ldb,
; CHECK-NEXT:   call void @zlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb,
; CHECK: vector:
; CHECK: call void @ztrsv_64_(ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %A, ptr %lda, ptr %B,
; CHECK: call void @ztrsv_64_(ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %A, ptr %lda, ptr %"B'",
; CHECK: matrix:
; CHECK: call void @ztrsm_64_(ptr @{{.+}}, ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %nrhs, ptr @getrs.fp.one{{[^,]*}}, ptr %A, ptr %lda, ptr %B, ptr %ldb,

; The routines are those of the library that Julia calls getrs from.
; CHECK: define internal void @"__enzyme_lowered_ejlstr$dgetrs_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %nrhs, ptr %B, ptr %ldb, ptr @[[JONE:getrs.one[^,]*]], ptr %n, ptr %ipiv, ptr @[[JONE]])
; CHECK: call void @"ejlstr$dtrsv_64_$libblastrampoline"(ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %A, ptr %lda, ptr %B, ptr @[[JONE]], i64 1, i64 1, i64 1)
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr @{{.+}}, ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %nrhs, ptr @{{.+}}, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: store i64 0, ptr %info, align 4
; CHECK-NEXT:   ret void

; The integers are converted to the pointers they stand for, and the call
; keeps the operand bundle of the call to getrs.
; CHECK: define internal void @[[JL]](
; CHECK: %[[DA:.+]] = inttoptr i64 %"Ai'ipc" to ptr
; CHECK-NEXT:   %[[PA:.+]] = inttoptr i64 %Ai to ptr
; CHECK-NEXT:   %[[PIPIV:.+]] = inttoptr i64 %ipivi to ptr
; CHECK-NEXT:   %[[DB:.+]] = inttoptr i64 %"Bi'ipc" to ptr
; CHECK-NEXT:   %[[PB:.+]] = inttoptr i64 %Bi to ptr
; CHECK-NEXT:   %[[PINFO:.+]] = inttoptr i64 %infoi to ptr
; CHECK-NEXT:   call void @"fwddiffe__enzyme_lowered_ejlstr$dgetrs_64_$libblastrampoline"(ptr %trans, ptr %n, ptr %nrhs, ptr %[[PA]], ptr %[[DA]], ptr %lda, ptr %[[PIPIV]], ptr %[[PB]], ptr %[[DB]], ptr %ldb, ptr %[[PINFO]]) [ "jl_roots"(ptr %A, ptr %"A'", ptr %ipiv, ptr %B, ptr %"B'") ]
; CHECK-NEXT:   ret void

; The invoke is redirected as a call, as getrs does not unwind.
; CHECK: define internal void @fwddiffef_invoke(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @fwddiffe__enzyme_lowered_dgetrs_64_{{[^ (]*}}(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT:   br label %cont

; CHECK: define internal void @__enzyme_lowered_sgetrs_(
; CHECK: call void @slaswp_(ptr %nrhs, ptr %B, ptr %ldb,
; CHECK: call void @strsv_(ptr %{{.+}}, ptr %trans, ptr %{{.+}}, ptr %n, ptr %A, ptr %lda, ptr %B, ptr @{{.+}}, i32 1, i32 1, i32 1)
; CHECK: store i32 0, ptr %info, align 4
; CHECK-NEXT:   ret void

; CHECK: define internal void @fwddiffef_status(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @fwddiffe__enzyme_lowered_sgetrs_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT:   ret void

; CHECK: define internal void @fwddiffef_inactive(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1)
; CHECK-NEXT:   ret void

; CHECK: define internal void @fwddiffef_custom(
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @[[CUSTOM:fixderivative_dgetrs_]](ptr %trans, ptr %"trans'", ptr %n, ptr %"n'", ptr %nrhs, ptr %"nrhs'", ptr %A, ptr %"A'", ptr %lda, ptr %"lda'", ptr %ipiv, ptr %"ipiv'", ptr %B, ptr %"B'", ptr %ldb, ptr %"ldb'", ptr %info, ptr %"info'")
; CHECK-NEXT:   ret void

; CHECK: define internal void @[[CUSTOM]](
; CHECK: call void @custom_getrs(

; CHECK: define internal void @fwddiffef_by_value(ptr %A, ptr %ipiv, ptr %B, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @cgetrs_(i8 78, i32 3, i32 1, ptr %A, i32 3, ptr %ipiv, ptr %B, i32 3, ptr %info)
; CHECK-NEXT:   ret void

; As for the routines it calls, the function only accesses its arguments and
; frees nothing.
; CHECK: attributes #[[LOWERED]] = { {{(argmemonly )?}}mustprogress nofree norecurse nosync nounwind willreturn{{( memory\(argmem: readwrite\))?}} }
