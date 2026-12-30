; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; getrf factors P A = L U. In the reverse pass a helper turns the adjoints of
; L and U, in place, into that of A, 64 columns at a time, from the factors and
; the pivots that the factorization returns.

declare void @dgetrf_64_(ptr, ptr, ptr, ptr, ptr, ptr)
declare void @"ejlstr$dgetrf_64_$libblastrampoline"(ptr, ptr, i64, ptr, i64, i64) "enzyme_math"="dgetrf_64_"
declare void @cblas_dgetrf(i32, i32, i32, ptr, i32, ptr, ptr)
declare void @__enzyme_autodiff(...)

define void @f_real(ptr noalias %m, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %ipiv, ptr noalias %info) {
entry:
  call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
  ret void
}

define void @active_A(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @const_A(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @rtact_A(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

; The factors and the pivots are overwritten after the factorization.
define void @f_overwrite(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
  store double 1.000000e+00, ptr %A, align 8
  store i64 1, ptr %ipiv, align 8
  ret void
}

define void @active_ow(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

; Julia passes the matrix, the pivots and info as integers.
define void @f_julia(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  %Ai = ptrtoint ptr %A to i64
  %ipivi = ptrtoint ptr %ipiv to i64
  %infoi = ptrtoint ptr %info to i64
  call void @"ejlstr$dgetrf_64_$libblastrampoline"(ptr %m, ptr %n, i64 %Ai, ptr %lda, i64 %ipivi, i64 %infoi)
  store i64 1, ptr %ipiv, align 8
  ret void
}

define void @active_julia(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_julia, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_cblas(i32 %layout, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %info) {
entry:
  call void @cblas_dgetrf(i32 %layout, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %m, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @active_A(
; CHECK: call void @[[ACT:diffef_real[^ (]*]](
; CHECK-LABEL: define void @const_A(
; CHECK: call void @[[CONST:diffef_real[^ (]*]](
; CHECK-LABEL: define void @rtact_A(
; CHECK: call void @[[RT:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_ow(
; CHECK: call void @[[OW:diffef_overwrite[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:diffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:diffef_cblas[^ (]*]](

; Nothing is copied if the factors and the pivots are not overwritten: the
; helper reads them from A and ipiv.
; CHECK: define internal void @[[ACT]](
; CHECK: call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:
; CHECK: call void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NEXT:   ret void

; The helper is not inlined, so that its panel is only on the stack while it
; runs. The blocks of 64 of the k = min(m, n) columns are visited from the
; last one.
; CHECK: define internal void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr {{[^,]*}} %m, ptr {{[^,]*}} %n, ptr {{[^,]*}} %F, ptr {{[^,]*}} %ldf, ptr {{[^,]*}} %ipiv, ptr noalias {{[^,]*}} %D, ptr {{[^,]*}} %ldd) #[[HELPER:[0-9]+]]
; CHECK: %getrf.panel = alloca [4096 x double], align 16
; CHECK-NEXT:   %getrf.sum = alloca double, align 8
; CHECK-NEXT:   %getrf.nonzero = alloca i1, align 1
; CHECK-NEXT:   %[[M:.+]] = load i64, ptr %m, align 4
; CHECK-NEXT:   %[[N:.+]] = load i64, ptr %n, align 4
; CHECK-NEXT:   %[[LT:.+]] = icmp slt i64 %[[M]], %[[N]]
; CHECK-NEXT:   %k = select i1 %[[LT]], i64 %[[M]], i64 %[[N]]
; CHECK-NEXT:   %[[ANY:.+]] = icmp sgt i64 %k, 0
; CHECK-NEXT:   br i1 %[[ANY]], label %work, label %exit

; The adjoint of A is zero, and nothing is done, if those of the factors are:
; their n columns of m entries are searched for a nonzero one.
; CHECK: work:
; CHECK-NEXT:   %[[LDF:.+]] = load i64, ptr %ldf, align 4
; CHECK-NEXT:   %[[LDD:.+]] = load i64, ptr %ldd, align 4
; CHECK-NEXT:   store i1 false, ptr %getrf.nonzero, align 1
; CHECK-NEXT:   br label %nz.strip.hdr

; CHECK: nonzero:
; CHECK: store i8 84, ptr %byref.trans.T, align 1
; CHECK: store i64 64, ptr %byref.panel.ld, align 4
; CHECK-NEXT:   %[[KM1:.+]] = sub i64 %k, 1
; CHECK-NEXT:   %[[BLOCKS:.+]] = sdiv i64 %[[KM1]], 64
; CHECK-NEXT:   %[[BEGIN:.+]] = mul i64 %[[BLOCKS]], 64
; CHECK-NEXT:   br label %blk.hdr

; CHECK: nz.strip.hdr:
; CHECK-NEXT:   %nz.strip.i = phi i64 [ 0, %work ], [ %nz.strip.next, %nz.scan.end ]
; CHECK-NEXT:   %[[STRIP:.+]] = icmp slt i64 %nz.strip.i, %[[N]]
; CHECK-NEXT:   br i1 %[[STRIP]], label %nz.strip.body, label %nz.strip.end

; The columns after the first one that has a nonzero entry are not read.
; CHECK: nz.strip.body:
; CHECK-NEXT:   %[[FOUND:.+]] = load i1, ptr %getrf.nonzero, align 1
; CHECK-NEXT:   %[[SEARCH:.+]] = xor i1 %[[FOUND]], true
; CHECK-NEXT:   br i1 %[[SEARCH]], label %nz.scan, label %nz.scan.end

; CHECK: nz.strip.end:
; CHECK-NEXT:   %[[NONZERO:.+]] = load i1, ptr %getrf.nonzero, align 1
; CHECK-NEXT:   br i1 %[[NONZERO]], label %nonzero, label %exit

; CHECK: nz.scan:
; CHECK-NEXT:   %[[OFF:.+]] = mul i64 %nz.strip.i, %[[LDD]]
; CHECK-NEXT:   %[[COL:.+]] = getelementptr double, ptr %D, i64 %[[OFF]]
; CHECK-NEXT:   br label %nz.elem.hdr

; CHECK: nz.elem.hdr:
; CHECK-NEXT:   %nz.elem.i = phi i64 [ 0, %nz.scan ], [ %nz.elem.next, %nz.elem.body ]
; CHECK-NEXT:   %[[ELEM:.+]] = icmp slt i64 %nz.elem.i, %[[M]]
; CHECK-NEXT:   br i1 %[[ELEM]], label %nz.elem.body, label %nz.elem.end

; NaN is not zero: the comparison has no fast-math flags.
; CHECK: nz.elem.body:
; CHECK-NEXT:   %[[PTR:.+]] = getelementptr double, ptr %[[COL]], i64 %nz.elem.i
; CHECK-NEXT:   %[[VAL:.+]] = load double, ptr %[[PTR]], align 8
; CHECK-NEXT:   %[[NZ:.+]] = fcmp une double %[[VAL]], 0.000000e+00
; CHECK-NEXT:   %[[PREV:.+]] = load i1, ptr %getrf.nonzero, align 1
; CHECK-NEXT:   %[[SEEN:.+]] = or i1 %[[PREV]], %[[NZ]]
; CHECK-NEXT:   store i1 %[[SEEN]], ptr %getrf.nonzero, align 1
; CHECK-NEXT:   %nz.elem.next = add i64 %nz.elem.i, 1
; CHECK-NEXT:   br label %nz.elem.hdr

; CHECK: blk.hdr:
; CHECK-NEXT:   %blk.i = phi i64 [ %[[BEGIN]], %nonzero ], [ %blk.next, %piv.end ]
; CHECK-NEXT:   %[[MORE:.+]] = icmp sge i64 %blk.i, 0
; CHECK-NEXT:   br i1 %[[MORE]], label %blk.body, label %blk.end

; A block of nb columns, with rows below it and columns beyond it.
; CHECK: blk.body:
; CHECK-NEXT:   %[[REM:.+]] = sub i64 %k, %blk.i
; CHECK-NEXT:   %[[SMALL:.+]] = icmp slt i64 %[[REM]], 64
; CHECK-NEXT:   %nb = select i1 %[[SMALL]], i64 %[[REM]], i64 64
; CHECK-NEXT:   %end = add i64 %blk.i, %nb
; CHECK-NEXT:   store i64 %nb, ptr %byref.nb, align 4
; CHECK-NEXT:   %below = sub i64 %[[M]], %end
; CHECK-NEXT:   %beyond = sub i64 %[[N]], %end
; CHECK-NEXT:   store i64 %below, ptr %byref.below, align 4
; CHECK-NEXT:   store i64 %beyond, ptr %byref.beyond, align 4
; CHECK: %F11 = getelementptr double, ptr %F, i64
; CHECK: %F21 = getelementptr double, ptr %F, i64
; CHECK: %F12 = getelementptr double, ptr %F, i64
; CHECK: %D11 = getelementptr double, ptr %D, i64
; CHECK: %D21 = getelementptr double, ptr %D, i64
; CHECK: %D12 = getelementptr double, ptr %D, i64
; CHECK: %D22 = getelementptr double, ptr %D, i64
; CHECK-NEXT:   %[[HASBELOW:.+]] = icmp sgt i64 %below, 0
; CHECK-NEXT:   %[[HASBEYOND:.+]] = icmp sgt i64 %beyond, 0
; CHECK-NEXT:   br i1 %[[HASBEYOND]], label %beyond1, label %beyond.end

; The rows of the adjoint are interchanged back after the last block.
; CHECK: blk.end:
; CHECK-NEXT:   store i64 1, ptr %byref.one, align 4
; CHECK-NEXT:   store i64 %k, ptr %byref.k, align 4
; CHECK-NEXT:   store i64 -1, ptr %byref.inc, align 4
; CHECK-NEXT:   call void @dlaswp_64_(ptr %n, ptr %D, ptr %ldd, ptr %byref.one, ptr %byref.k, ptr %ipiv, ptr %byref.inc)
; CHECK-NEXT:   br label %exit

; D21 -= D22 F12^T and D12 = L11^-T (D12 - F21^T D22). The panel is
; -D12 F12^T.
; CHECK: beyond1:
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.T, ptr %byref.below, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.minus.one, ptr %D22, ptr %ldd, ptr %F12, ptr %ldf, ptr %byref.fp.one, ptr %D21, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.T, ptr %byref.trans.N, ptr %byref.nb, ptr %byref.beyond, ptr %byref.below, ptr %byref.fp.minus.one, ptr %F21, ptr %ldf, ptr %D22, ptr %ldd, ptr %byref.fp.one, ptr %D12, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsm_64_(ptr %byref.side.L, ptr %byref.uplo.L, ptr %byref.trans.T, ptr %byref.diag.U, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.one, ptr %F11, ptr %ldf, ptr %D12, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.T, ptr %byref.nb, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.minus.one, ptr %D12, ptr %ldd, ptr %F12, ptr %ldf, ptr %byref.fp.zero, ptr %getrf.panel, ptr %byref.panel.ld, i64 1, i64 1)
; CHECK-NEXT:   br label %col.hdr

; CHECK: beyond.end:
; CHECK-NEXT:   br i1 %[[HASBELOW]], label %below2, label %below.end

; What the panel has below its diagonal is added to D11.
; CHECK: row.body:
; CHECK: %[[PANEL:.+]] = getelementptr double, ptr %getrf.panel, i64 %{{.+}}
; CHECK: %[[ELEM:.+]] = getelementptr double, ptr %D11, i64 %{{.+}}
; CHECK-NEXT:   %[[LOWER:.+]] = icmp sgt i64 %row.i, %col.i
; CHECK-NEXT:   %[[VAL:.+]] = load double, ptr %[[PANEL]], align 8
; CHECK-NEXT:   %[[SEL:.+]] = select fast i1 %[[LOWER]], double %[[VAL]], double 0.000000e+00
; CHECK-NEXT:   %[[OLD:.+]] = load double, ptr %[[ELEM]], align 8
; CHECK-NEXT:   %[[NEW:.+]] = fadd fast double %[[OLD]], %[[SEL]]
; CHECK-NEXT:   store double %[[NEW]], ptr %[[ELEM]], align 8

; D21 = D21 U11^-T. The upper triangle of the panel, -F21^T D21, is added to
; D11.
; CHECK: below2:
; CHECK-NEXT:   call void @dtrsm_64_(ptr %byref.side.R, ptr %byref.uplo.U, ptr %byref.trans.T, ptr %byref.diag.N, ptr %byref.below, ptr %byref.nb, ptr %byref.fp.one, ptr %F11, ptr %ldf, ptr %D21, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.T, ptr %byref.trans.N, ptr %byref.nb, ptr %byref.nb, ptr %byref.below, ptr %byref.fp.minus.one, ptr %F21, ptr %ldf, ptr %D21, ptr %ldd, ptr %byref.fp.zero, ptr %getrf.panel, ptr %byref.panel.ld, i64 1, i64 1)
; CHECK-NEXT:   br label %col.hdr3

; The loops over the block on the diagonal start from its last row but one:
; no row is eliminated with the last one.
; CHECK: below.end:
; CHECK-NEXT:   %[[LAST:.+]] = sub i64 %nb, 1
; CHECK-NEXT:   %[[START:.+]] = sub i64 %[[LAST]], 1
; CHECK-NEXT:   br label %piv.hdr

; CHECK: %[[UPPER:.+]] = icmp sle i64 %[[ROW:row.i[0-9]*]], %[[COL:col.i[0-9]*]]
; CHECK-NEXT:   %[[UVAL:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[USEL:.+]] = select fast i1 %[[UPPER]], double %[[UVAL]], double 0.000000e+00

; CHECK: piv.hdr:
; CHECK-NEXT:   %piv.i = phi i64 [ %[[START]], %below.end ], [ %piv.next, %l.end ]
; CHECK-NEXT:   %[[ISPIV:.+]] = icmp sge i64 %piv.i, 0
; CHECK-NEXT:   br i1 %[[ISPIV]], label %piv.body, label %piv.end

; CHECK: piv.body:
; CHECK-NEXT:   %[[P1:.+]] = add i64 %piv.i, 1
; CHECK-NEXT:   br label %u.hdr

; CHECK: piv.end:
; CHECK-NEXT:   %blk.next = add i64 %blk.i, -64
; CHECK-NEXT:   br label %blk.hdr

; The adjoint of D(i, c) -= dL(i, p) U(p, c) + L(i, p) dU(p, c). The sum over
; the rows i that is subtracted from the adjoint of dU(p, c) is accumulated
; out of the matrix.
; CHECK: u.body:
; CHECK: %[[UPC:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr %getrf.sum, align 8
; CHECK-NEXT:   br label %s.hdr

; CHECK: u.end:
; CHECK: %[[PIVOT:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[INV:.+]] = fdiv double 1.000000e+00, %[[PIVOT]]
; CHECK-NEXT:   store double 0.000000e+00, ptr %getrf.sum, align 8
; CHECK-NEXT:   br label %l.hdr

; CHECK: s.body:
; CHECK: %[[DIC:.+]] = load double, ptr %{{.+}}, align 8
; CHECK: %[[DLU:.+]] = fmul fast double %[[DIC]], %[[UPC]]
; CHECK-NEXT:   %[[DIP:.+]] = load double, ptr %[[DIPPTR:.+]], align 8
; CHECK-NEXT:   %[[SUB:.+]] = fsub fast double %[[DIP]], %[[DLU]]
; CHECK-NEXT:   store double %[[SUB]], ptr %[[DIPPTR]], align 8
; CHECK: %[[LIP:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[LDU:.+]] = fmul fast double %[[LIP]], %[[DIC]]
; CHECK-NEXT:   %[[SUM:.+]] = load double, ptr %getrf.sum, align 8
; CHECK-NEXT:   %[[ACC:.+]] = fadd fast double %[[SUM]], %[[LDU]]
; CHECK-NEXT:   store double %[[ACC]], ptr %getrf.sum, align 8
; CHECK-NEXT:   %s.next = add i64 %s.i, 1
; CHECK-NEXT:   br label %s.hdr

; CHECK: s.end:
; CHECK: %[[TOTAL:.+]] = load double, ptr %getrf.sum, align 8
; CHECK-NEXT:   %[[DPC:.+]] = load double, ptr %[[DPCPTR:.+]], align 8
; CHECK-NEXT:   %[[DPCNEW:.+]] = fsub fast double %[[DPC]], %[[TOTAL]]
; CHECK-NEXT:   store double %[[DPCNEW]], ptr %[[DPCPTR]], align 8
; CHECK-NEXT:   %u.next = add i64 %u.i, 1
; CHECK-NEXT:   br label %u.hdr

; The adjoint of dL(i, p) = (D(i, p) - L(i, p) dU(p, p)) / U(p, p).
; CHECK: l.body:
; CHECK: %[[DLIP:.+]] = load double, ptr %[[DLIPPTR:.+]], align 8
; CHECK-NEXT:   %[[QUOT:.+]] = fmul fast double %[[DLIP]], %[[INV]]
; CHECK-NEXT:   store double %[[QUOT]], ptr %[[DLIPPTR]], align 8
; CHECK: %[[LIP2:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[LQ:.+]] = fmul fast double %[[LIP2]], %[[QUOT]]
; CHECK-NEXT:   %[[SUM2:.+]] = load double, ptr %getrf.sum, align 8
; CHECK-NEXT:   %[[ACC2:.+]] = fadd fast double %[[SUM2]], %[[LQ]]
; CHECK-NEXT:   store double %[[ACC2]], ptr %getrf.sum, align 8
; CHECK-NEXT:   %l.next = add i64 %l.i, 1
; CHECK-NEXT:   br label %l.hdr

; CHECK: l.end:
; CHECK: %[[TOTAL2:.+]] = load double, ptr %getrf.sum, align 8
; CHECK-NEXT:   %[[DPP:.+]] = load double, ptr %[[DPPPTR:.+]], align 8
; CHECK-NEXT:   %[[DPPNEW:.+]] = fsub fast double %[[DPP]], %[[TOTAL2]]
; CHECK-NEXT:   store double %[[DPPNEW]], ptr %[[DPPPTR]], align 8
; CHECK-NEXT:   %piv.next = add i64 %piv.i, -1
; CHECK-NEXT:   br label %piv.hdr

; Nothing is done to a matrix that is not active.
; CHECK: define internal void @[[CONST]](
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT:   ret void

; With runtime activity, nothing is done to an adjoint that is the matrix
; itself.
; CHECK: define internal void @[[RT]](
; CHECK: %rt.tmp.inactive.A = icmp eq ptr %"A'", %A
; CHECK-NEXT:   call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK: br i1 %rt.tmp.inactive.A, label %invertentry.A.done, label %invertentry.A.active
; CHECK: invertentry.A.active:
; CHECK-NEXT:   call void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NEXT:   br label %invertentry.A.done

; The factors and the pivots, of which there are min(m, n), are copied after
; the factorization if they are overwritten later, along with the dimensions.
; The leading dimension of the copy of the factors is their number of rows.
; CHECK: define internal void @[[OW]](ptr %m, ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %info)
; CHECK: call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   %avld.m = load i64, ptr %m, align 4
; CHECK-NEXT:   %avld.n = load i64, ptr %n, align 4
; CHECK-NEXT:   %avld.lda = load i64, ptr %lda, align 4
; CHECK-NEXT:   %[[M:.+]] = load i64, ptr %m, align 4
; CHECK-NEXT:   %[[N:.+]] = load i64, ptr %n, align 4
; CHECK-NEXT:   %[[SIZE:.+]] = mul i64 %[[M]], %[[N]]
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %[[SIZE]], 8
; CHECK-NEXT:   %[[FACTORS:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK: %[[PM:.+]] = load i64, ptr %m, align 4
; CHECK-NEXT:   %[[PN:.+]] = load i64, ptr %n, align 4
; CHECK-NEXT:   %[[LESS:.+]] = icmp slt i64 %[[PN]], %[[PM]]
; CHECK-NEXT:   %[[MIN:.+]] = select i1 %[[LESS]], i64 %[[PN]], i64 %[[PM]]
; CHECK-NEXT:   %[[NONPOS:.+]] = icmp sle i64 %[[MIN]], 0
; CHECK-NEXT:   %[[COUNT:.+]] = select i1 %[[NONPOS]], i64 0, i64 %[[MIN]]
; CHECK-NEXT:   %[[PSIZE:.+]] = mul nuw nsw i64 %[[COUNT]], 8
; CHECK-NEXT:   %[[PIVOTS:.+]] = tail call noalias nonnull ptr @malloc(i64 %[[PSIZE]])
; CHECK-NEXT:   %[[BYTES:.+]] = mul i64 %[[COUNT]], 8
; CHECK-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %[[PIVOTS]], ptr %ipiv, i64 %[[BYTES]], i1 false)
; CHECK-NEXT:   store double 1.000000e+00, ptr %A, align 8
; CHECK-NEXT:   store i64 1, ptr %ipiv, align 8
; CHECK: store i64 %avld.m, ptr %byref.m, align 4
; CHECK-NEXT:   store i64 %avld.n, ptr %byref.n, align 4
; CHECK-NEXT:   store i64 %avld.lda, ptr %byref.lda, align 4
; CHECK: call void @__enzyme_getrf_rev_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %byref.m, ptr %byref.n, ptr %[[FACTORS]], ptr %byref.m, ptr %[[PIVOTS]], ptr %"A'", ptr %byref.lda)
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[FACTORS]])
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[PIVOTS]])

; The helper calls the routines of the library that Julia calls getrf from,
; and passes matrices and pivots as integers like Julia does.
; CHECK: define internal void @[[JL]](
; CHECK: call void @__enzyme_getrf_rev_d_64__ejlstr_libblastrampoline_p0_p0_i64_p0_i64_i64_p0(ptr %byref.m, ptr %byref.n, i64 %{{.+}}, ptr %byref.m, i64 %{{.+}}, i64 %"Ai'ipc", ptr %byref.lda)
; CHECK: define internal void @__enzyme_getrf_rev_d_64__ejlstr_libblastrampoline_p0_p0_i64_p0_i64_i64_p0(ptr {{[^,]*}} %m, ptr {{[^,]*}} %n, i64 %F, ptr {{[^,]*}} %ldf, i64 %ipiv, i64 %D, ptr {{[^,]*}} %ldd)
; CHECK: %[[JPANEL:.+]] = ptrtoint ptr %getrf.panel to i64
; CHECK: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %D, ptr %ldd, ptr %byref.one, ptr %byref.k, i64 %ipiv, ptr %byref.inc)
; CHECK: call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.N, ptr %byref.trans.T, ptr %byref.below, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.minus.one, i64 %D22, ptr %ldd, i64 %F12, ptr %ldf, ptr %byref.fp.one, i64 %D21, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.T, ptr %byref.trans.N, ptr %byref.nb, ptr %byref.beyond, ptr %byref.below, ptr %byref.fp.minus.one, i64 %F21, ptr %ldf, i64 %D22, ptr %ldd, ptr %byref.fp.one, i64 %D12, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr %byref.side.L, ptr %byref.uplo.L, ptr %byref.trans.T, ptr %byref.diag.U, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.one, i64 %F11, ptr %ldf, i64 %D12, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.N, ptr %byref.trans.T, ptr %byref.nb, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.minus.one, i64 %D12, ptr %ldd, i64 %F12, ptr %ldf, ptr %byref.fp.zero, i64 %[[JPANEL]], ptr %byref.panel.ld, i64 1, i64 1)
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr %byref.side.R, ptr %byref.uplo.U, ptr %byref.trans.T, ptr %byref.diag.N, ptr %byref.below, ptr %byref.nb, ptr %byref.fp.one, i64 %F11, ptr %ldf, i64 %D21, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.T, ptr %byref.trans.N, ptr %byref.nb, ptr %byref.nb, ptr %byref.below, ptr %byref.fp.minus.one, i64 %F21, ptr %ldf, i64 %D21, ptr %ldd, ptr %byref.fp.zero, i64 %[[JPANEL]], ptr %byref.panel.ld, i64 1, i64 1)

; With the CBLAS interface the helper takes the layout, which it passes on and
; addresses the matrices according to, and flags are enum values.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @__enzyme_getrf_rev_cblas_d_i32_i32_i32_p0_i32_p0_p0_i32(i32 %layout, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %"A'", i32 %lda)
; CHECK: define internal void @__enzyme_getrf_rev_cblas_d_i32_i32_i32_p0_i32_p0_p0_i32(i32 %layout, i32 %m, i32 %n, ptr {{[^,]*}} %F, i32 %ldf, ptr {{[^,]*}} %ipiv, ptr noalias {{[^,]*}} %D, i32 %ldd)
; CHECK: work:
; CHECK-NEXT:   %[[ROWMAJOR:.+]] = icmp eq i32 %layout, 101
; CHECK-NEXT:   %[[STRIPS:.+]] = select i1 %[[ROWMAJOR]], i32 %m, i32 %n
; CHECK-NEXT:   %[[LEN:.+]] = select i1 %[[ROWMAJOR]], i32 %n, i32 %m
; CHECK-NEXT:   store i1 false, ptr %getrf.nonzero, align 1
; CHECK-NEXT:   br label %nz.strip.hdr
; CHECK: nz.strip.hdr:
; CHECK-NEXT:   %nz.strip.i = phi i32 [ 0, %work ], [ %nz.strip.next, %nz.scan.end ]
; CHECK-NEXT:   %[[STRIP:.+]] = icmp slt i32 %nz.strip.i, %[[STRIPS]]
; CHECK: nz.scan:
; CHECK-NEXT:   %[[LDD:.+]] = sext i32 %ldd to i64
; CHECK-NEXT:   %[[IDX:.+]] = sext i32 %nz.strip.i to i64
; CHECK-NEXT:   %[[OFF:.+]] = mul i64 %[[IDX]], %[[LDD]]
; CHECK-NEXT:   %[[ROW:.+]] = getelementptr double, ptr %D, i64 %[[OFF]]
; CHECK: nz.elem.hdr:
; CHECK-NEXT:   %nz.elem.i = phi i32 [ 0, %nz.scan ], [ %nz.elem.next, %nz.elem.body ]
; CHECK-NEXT:   %[[ELEM:.+]] = icmp slt i32 %nz.elem.i, %[[LEN]]
; CHECK: call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %D, i32 %ldd, i32 1, i32 %k, ptr %ipiv, i32 -1)
; CHECK: call void @cblas_dgemm(i32 %layout, i32 111, i32 112, i32 %below, i32 %nb, i32 %beyond, double -1.000000e+00, ptr %D22, i32 %ldd, ptr %F12, i32 %ldf, double 1.000000e+00, ptr %D21, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 112, i32 111, i32 %nb, i32 %beyond, i32 %below, double -1.000000e+00, ptr %F21, i32 %ldf, ptr %D22, i32 %ldd, double 1.000000e+00, ptr %D12, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dtrsm(i32 %layout, i32 141, i32 122, i32 112, i32 132, i32 %nb, i32 %beyond, double 1.000000e+00, ptr %F11, i32 %ldf, ptr %D12, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 111, i32 112, i32 %nb, i32 %nb, i32 %beyond, double -1.000000e+00, ptr %D12, i32 %ldd, ptr %F12, i32 %ldf, double 0.000000e+00, ptr %getrf.panel, i32 64)
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 142, i32 121, i32 112, i32 131, i32 %below, i32 %nb, double 1.000000e+00, ptr %F11, i32 %ldf, ptr %D21, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 112, i32 111, i32 %nb, i32 %nb, i32 %below, double -1.000000e+00, ptr %F21, i32 %ldf, ptr %D21, i32 %ldd, double 0.000000e+00, ptr %getrf.panel, i32 64)

; CHECK: attributes #[[HELPER]] = { {{.*}}noinline{{.*}} }
