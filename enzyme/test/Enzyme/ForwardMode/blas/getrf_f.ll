; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; getrf factors P A = L U. After it, a helper turns the tangent of A, in place,
; into those of L and U, 64 columns at a time.

declare void @dgetrf_64_(ptr, ptr, ptr, ptr, ptr, ptr)
declare void @zgetrf_64_(ptr, ptr, ptr, ptr, ptr, ptr)
declare void @"ejlstr$dgetrf_64_$libblastrampoline"(ptr, ptr, i64, ptr, i64, i64) "enzyme_math"="dgetrf_64_"
declare void @cblas_dgetrf(i32, i32, i32, ptr, i32, ptr, ptr)
declare void @__enzyme_fwddiff(...)
declare void @__enzyme_fwdsplit(...)

define void @f_real(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
  ret void
}

define void @active_A(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @const_A(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @vec_active_A(ptr %m, ptr %n, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @rtact_A(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_complex(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void @zgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
  ret void
}

define void @active_complex(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

; Julia passes the matrix, the pivots and info as integers.
define void @f_julia(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  %Ai = ptrtoint ptr %A to i64
  %ipivi = ptrtoint ptr %ipiv to i64
  %infoi = ptrtoint ptr %info to i64
  call void @"ejlstr$dgetrf_64_$libblastrampoline"(ptr %m, ptr %n, i64 %Ai, ptr %lda, i64 %ipivi, i64 %infoi)
  ret void
}

define void @active_julia(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_cblas(i32 %layout, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %info) {
entry:
  call void @cblas_dgetrf(i32 %layout, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %m, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

; In split mode, the factors and the pivots that are overwritten afterwards
; are copied for the pass that computes the tangent.
define void @f_overwrite(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
  store double 1.000000e+00, ptr %A, align 8
  store i64 1, ptr %ipiv, align 8
  ret void
}

define void @split_overwrite(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @f_overwrite, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info, ptr %tape)
  ret void
}

; CHECK-LABEL: define void @active_A(
; CHECK: call void @[[ACT:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @const_A(
; CHECK: call void @[[CONST:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @vec_active_A(
; CHECK: call void @[[VEC:fwddiffe2f_real[^ (]*]](
; CHECK-LABEL: define void @rtact_A(
; CHECK: call void @[[RT:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:fwddiffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](
; CHECK-LABEL: define void @split_overwrite(
; CHECK: call void @[[SPLIT:fwddiffef_overwrite[^ (]*]](

; The helper reads the factors and the pivots that the factorization leaves
; in A and ipiv.
; CHECK: define internal void @[[ACT]](ptr %m, ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %info)
; CHECK: call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %"A'", ptr %lda)
; CHECK-NEXT:   ret void

; The helper is not inlined, so that its panel is only on the stack while it
; runs. There are k = min(m, n) pivots.
; CHECK: define internal void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr {{[^,]*}} %m, ptr {{[^,]*}} %n, ptr {{[^,]*}} %F, ptr {{[^,]*}} %ldf, ptr {{[^,]*}} %ipiv, ptr noalias {{[^,]*}} %D, ptr {{[^,]*}} %ldd) #[[HELPER:[0-9]+]]
; CHECK: %getrf.panel = alloca [4096 x double], align 16
; CHECK-NEXT:   %[[M:.+]] = load i64, ptr %m, align 4
; CHECK-NEXT:   %[[N:.+]] = load i64, ptr %n, align 4
; CHECK-NEXT:   %[[LT:.+]] = icmp slt i64 %[[M]], %[[N]]
; CHECK-NEXT:   %k = select i1 %[[LT]], i64 %[[M]], i64 %[[N]]
; CHECK-NEXT:   %[[ANY:.+]] = icmp sgt i64 %k, 0
; CHECK-NEXT:   br i1 %[[ANY]], label %work, label %exit

; The rows of the tangent are interchanged like those of the matrix.
; CHECK: work:
; CHECK-NEXT:   %[[LDF:.+]] = load i64, ptr %ldf, align 4
; CHECK-NEXT:   %[[LDD:.+]] = load i64, ptr %ldd, align 4
; CHECK: store i64 64, ptr %byref.panel.ld, align 4
; CHECK-NEXT:   store i64 1, ptr %byref.one, align 4
; CHECK-NEXT:   store i64 %k, ptr %byref.k, align 4
; CHECK-NEXT:   store i64 1, ptr %byref.inc, align 4
; CHECK-NEXT:   call void @dlaswp_64_(ptr %n, ptr %D, ptr %ldd, ptr %byref.one, ptr %byref.k, ptr %ipiv, ptr %byref.inc)
; CHECK-NEXT:   br label %blk.hdr

; CHECK: blk.hdr:
; CHECK-NEXT:   %blk.i = phi i64 [ 0, %work ], [ %blk.next, %beyond.end ]
; CHECK-NEXT:   %[[MORE:.+]] = icmp slt i64 %blk.i, %k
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
; CHECK-NEXT:   %[[LAST:.+]] = sub i64 %nb, 1
; CHECK-NEXT:   br label %piv.hdr

; The loops over the block on the diagonal. No row is eliminated with its
; last one.
; CHECK: piv.hdr:
; CHECK-NEXT:   %piv.i = phi i64 [ 0, %blk.body ], [ %piv.next, %u.end ]
; CHECK-NEXT:   %[[ISPIV:.+]] = icmp slt i64 %piv.i, %[[LAST]]
; CHECK-NEXT:   br i1 %[[ISPIV]], label %piv.body, label %piv.end

; CHECK: piv.body:
; CHECK-NEXT:   %[[P1:.+]] = add i64 %piv.i, 1
; CHECK: %[[PIVOT:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[INV:.+]] = fdiv double 1.000000e+00, %[[PIVOT]]
; CHECK: %[[DPP:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   br label %l.hdr

; CHECK: piv.end:
; CHECK-NEXT:   br i1 %[[HASBELOW]], label %below1, label %below.end

; dL(i, p) = (D(i, p) - L(i, p) dU(p, p)) / U(p, p)
; CHECK: l.hdr:
; CHECK-NEXT:   %l.i = phi i64 [ %[[P1]], %piv.body ], [ %l.next, %l.body ]
; CHECK: l.body:
; CHECK: %[[LIP:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[LDU:.+]] = fmul fast double %[[LIP]], %[[DPP]]
; CHECK-NEXT:   %[[DIP:.+]] = load double, ptr %[[DIPPTR:.+]], align 8
; CHECK-NEXT:   %[[REST:.+]] = fsub fast double %[[DIP]], %[[LDU]]
; CHECK-NEXT:   %[[DLIP:.+]] = fmul fast double %[[REST]], %[[INV]]
; CHECK-NEXT:   store double %[[DLIP]], ptr %[[DIPPTR]], align 8
; CHECK-NEXT:   %l.next = add i64 %l.i, 1
; CHECK-NEXT:   br label %l.hdr

; D(i, c) -= dL(i, p) U(p, c) + L(i, p) dU(p, c)
; CHECK: u.hdr:
; CHECK-NEXT:   %u.i = phi i64 [ %[[P1]], %l.end ], [ %u.next, %s.end ]
; CHECK: u.body:
; CHECK: %[[UPC:.+]] = load double, ptr %{{.+}}, align 8
; CHECK: %[[DPC:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   br label %s.hdr
; CHECK: s.hdr:
; CHECK-NEXT:   %s.i = phi i64 [ %[[P1]], %u.body ], [ %s.next, %s.body ]
; CHECK: s.body:
; CHECK: %[[DL:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[DLU:.+]] = fmul fast double %[[DL]], %[[UPC]]
; CHECK: %[[L:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[LDU2:.+]] = fmul fast double %[[L]], %[[DPC]]
; CHECK-NEXT:   %[[DIC:.+]] = load double, ptr %[[DICPTR:.+]], align 8
; CHECK-NEXT:   %[[SUB1:.+]] = fsub fast double %[[DIC]], %[[DLU]]
; CHECK-NEXT:   %[[SUB2:.+]] = fsub fast double %[[SUB1]], %[[LDU2]]
; CHECK-NEXT:   store double %[[SUB2]], ptr %[[DICPTR]], align 8
; CHECK-NEXT:   %s.next = add i64 %s.i, 1
; CHECK-NEXT:   br label %s.hdr

; CHECK: below.end:
; CHECK-NEXT:   br i1 %[[HASBEYOND]], label %beyond2, label %beyond.end

; D21 = (D21 - F21 dU11) U11^-1
; CHECK: col.end:
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %byref.below, ptr %byref.nb, ptr %byref.nb, ptr %byref.fp.minus.one, ptr %F21, ptr %ldf, ptr %getrf.panel, ptr %byref.panel.ld, ptr %byref.fp.one, ptr %D21, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsm_64_(ptr %byref.side.R, ptr %byref.uplo.U, ptr %byref.trans.N, ptr %byref.diag.N, ptr %byref.below, ptr %byref.nb, ptr %byref.fp.one, ptr %F11, ptr %ldf, ptr %D21, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   br label %below.end

; where dU11 is the upper triangle of D11, in a panel that is zero below it.
; CHECK: row.body:
; CHECK: %[[PANEL:.+]] = getelementptr double, ptr %getrf.panel, i64 %{{.+}}
; CHECK: %[[ELEM:.+]] = getelementptr double, ptr %D11, i64 %{{.+}}
; CHECK-NEXT:   %[[UPPER:.+]] = icmp sle i64 %row.i, %col.i
; CHECK-NEXT:   %[[VAL:.+]] = load double, ptr %[[ELEM]], align 8
; CHECK-NEXT:   %[[SEL:.+]] = select fast i1 %[[UPPER]], double %[[VAL]], double 0.000000e+00
; CHECK-NEXT:   store double %[[SEL]], ptr %[[PANEL]], align 8

; CHECK: beyond.end:
; CHECK-NEXT:   %blk.next = add i64 %blk.i, 64
; CHECK-NEXT:   br label %blk.hdr

; D12 = L11^-1 (D12 - dL11 F12), and D22 -= D21 F12 + F21 D12 is the tangent
; that the next block starts from.
; CHECK: call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %byref.nb, ptr %byref.beyond, ptr %byref.nb, ptr %byref.fp.minus.one, ptr %getrf.panel, ptr %byref.panel.ld, ptr %F12, ptr %ldf, ptr %byref.fp.one, ptr %D12, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsm_64_(ptr %byref.side.L, ptr %byref.uplo.L, ptr %byref.trans.N, ptr %byref.diag.U, ptr %byref.nb, ptr %byref.beyond, ptr %byref.fp.one, ptr %F11, ptr %ldf, ptr %D12, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %byref.below, ptr %byref.beyond, ptr %byref.nb, ptr %byref.fp.minus.one, ptr %D21, ptr %ldd, ptr %F12, ptr %ldf, ptr %byref.fp.one, ptr %D22, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @dgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %byref.below, ptr %byref.beyond, ptr %byref.nb, ptr %byref.fp.minus.one, ptr %F21, ptr %ldf, ptr %D12, ptr %ldd, ptr %byref.fp.one, ptr %D22, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   br label %beyond.end

; where dL11 is the part of D11 below its diagonal, in a panel that is zero
; elsewhere.
; CHECK: %[[LOWER:.+]] = icmp sgt i64 %[[ROW:row.i[0-9]*]], %[[COL:col.i[0-9]*]]
; CHECK-NEXT:   %[[LVAL:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[LSEL:.+]] = select fast i1 %[[LOWER]], double %[[LVAL]], double 0.000000e+00
; CHECK-NEXT:   store double %[[LSEL]], ptr %{{.+}}, align 8

; Nothing is done to a matrix that is not active.
; CHECK: define internal void @[[CONST]](ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   ret void

; Each tangent of a batch is turned into those of the factors.
; CHECK: define internal void @[[VEC]](ptr %m, ptr %n, ptr %A, [2 x ptr] %"A'", ptr %lda, ptr %ipiv, ptr %info)
; CHECK: call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   %[[DA0:.+]] = extractvalue [2 x ptr] %"A'", 0
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %[[DA0]], ptr %lda)
; CHECK-NEXT:   %[[DA1:.+]] = extractvalue [2 x ptr] %"A'", 1
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %[[DA1]], ptr %lda)
; CHECK-NEXT:   ret void

; With runtime activity, the helper is only called for a tangent that is not
; the matrix itself.
; CHECK: define internal void @[[RT]](ptr %m, ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %info)
; CHECK: call void @dgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK-NEXT:   %rt.active.A = icmp ne ptr %"A'", %A
; CHECK: br i1 %rt.active.A, label %[[ACTIVE:.+]], label %{{.+}}
; CHECK: [[ACTIVE]]:
; CHECK-NEXT:   call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr {{(readonly )?}}%m, ptr {{(readonly )?}}%n, ptr {{(readonly )?}}%A, ptr {{(readonly )?}}%lda, ptr {{(readonly )?}}%ipiv, ptr %"A'", ptr {{(readonly )?}}%lda)

; The helper is the same for complex matrices, with the complex routines and
; with complex products and quotients in its loops. The inverse of a pivot
; x + i y with |x| >= |y| is (1 - i r) / (x + y r) for r = y / x, and likewise
; with x and y exchanged otherwise, which does not overflow or underflow unless
; the inverse does.
; CHECK: define internal void @[[CPLX]](
; CHECK: call void @zgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
; CHECK: define internal void @__enzyme_getrf_fwd_z_64__p0_p0_p0_p0_p0_p0_p0(
; CHECK: %getrf.panel = alloca [4096 x <2 x double>], align 16
; CHECK: call void @zlaswp_64_(ptr %n, ptr %D, ptr %ldd, ptr %byref.one, ptr %byref.k, ptr %ipiv, ptr %byref.inc)
; CHECK: piv.body:
; CHECK: %[[ZPIVOT:.+]] = load <2 x double>, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[RE:.+]] = extractelement <2 x double> %[[ZPIVOT]], i64 0
; CHECK-NEXT:   %[[IM:.+]] = extractelement <2 x double> %[[ZPIVOT]], i64 1
; CHECK-NEXT:   %[[ABSRE:.+]] = call double @llvm.fabs.f64(double %[[RE]])
; CHECK-NEXT:   %[[ABSIM:.+]] = call double @llvm.fabs.f64(double %[[IM]])
; CHECK-NEXT:   %[[RELARGER:.+]] = fcmp oge double %[[ABSRE]], %[[ABSIM]]
; CHECK-NEXT:   %[[X:.+]] = select i1 %[[RELARGER]], double %[[RE]], double %[[IM]]
; CHECK-NEXT:   %[[Y:.+]] = select i1 %[[RELARGER]], double %[[IM]], double %[[RE]]
; CHECK-NEXT:   %[[R:.+]] = fdiv double %[[Y]], %[[X]]
; CHECK-NEXT:   %[[YR:.+]] = fmul double %[[Y]], %[[R]]
; CHECK-NEXT:   %[[DENOM:.+]] = fadd double %[[X]], %[[YR]]
; CHECK-NEXT:   %[[T:.+]] = fdiv double 1.000000e+00, %[[DENOM]]
; CHECK-NEXT:   %[[RT:.+]] = fmul double %[[R]], %[[T]]
; CHECK-NEXT:   %[[INVRE:.+]] = select i1 %[[RELARGER]], double %[[T]], double %[[RT]]
; CHECK-NEXT:   %[[NEGIM:.+]] = select i1 %[[RELARGER]], double %[[RT]], double %[[T]]
; CHECK-NEXT:   %[[INVIM:.+]] = fneg double %[[NEGIM]]
; CHECK-NEXT:   %[[ZINV0:.+]] = insertelement <2 x double> undef, double %[[INVRE]], i64 0
; CHECK-NEXT:   %[[ZINV:.+]] = insertelement <2 x double> %[[ZINV0]], double %[[INVIM]], i64 1
; CHECK: %[[ZDPP:.+]] = load <2 x double>, ptr %{{.+}}, align 8
; CHECK-NEXT:   br label %l.hdr
; CHECK: l.body:
; CHECK: %[[ZLIP:.+]] = load <2 x double>, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[AR:.+]] = extractelement <2 x double> %[[ZLIP]], i64 0
; CHECK-NEXT:   %[[AI:.+]] = extractelement <2 x double> %[[ZLIP]], i64 1
; CHECK-NEXT:   %[[BR:.+]] = extractelement <2 x double> %[[ZDPP]], i64 0
; CHECK-NEXT:   %[[BI:.+]] = extractelement <2 x double> %[[ZDPP]], i64 1
; CHECK-NEXT:   %[[RR:.+]] = fmul fast double %[[AR]], %[[BR]]
; CHECK-NEXT:   %[[II:.+]] = fmul fast double %[[AI]], %[[BI]]
; CHECK-NEXT:   %[[RI:.+]] = fmul fast double %[[AR]], %[[BI]]
; CHECK-NEXT:   %[[IR:.+]] = fmul fast double %[[AI]], %[[BR]]
; CHECK-NEXT:   %[[PRE:.+]] = fsub fast double %[[RR]], %[[II]]
; CHECK-NEXT:   %[[PIM:.+]] = fadd fast double %[[RI]], %[[IR]]
; CHECK-NEXT:   %[[PROD0:.+]] = insertelement <2 x double> undef, double %[[PRE]], i64 0
; CHECK-NEXT:   %[[PROD:.+]] = insertelement <2 x double> %[[PROD0]], double %[[PIM]], i64 1
; CHECK-NEXT:   %[[ZDIP:.+]] = load <2 x double>, ptr %{{.+}}, align 8
; CHECK-NEXT:   %[[ZREST:.+]] = fsub fast <2 x double> %[[ZDIP]], %[[PROD]]
; CHECK: call void @zgemm_64_(ptr %byref.trans.N, ptr %byref.trans.N, ptr %byref.below, ptr %byref.nb, ptr %byref.nb, ptr %byref.fp.minus.one, ptr %F21, ptr %ldf, ptr %getrf.panel, ptr %byref.panel.ld, ptr %byref.fp.one, ptr %D21, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @ztrsm_64_(ptr %byref.side.R, ptr %byref.uplo.U, ptr %byref.trans.N, ptr %byref.diag.N, ptr %byref.below, ptr %byref.nb, ptr %byref.fp.one, ptr %F11, ptr %ldf, ptr %D21, ptr %ldd, i64 1, i64 1, i64 1, i64 1)
; CHECK: select fast i1 %{{.+}}, <2 x double> %{{.+}}, <2 x double> zeroinitializer

; The helper calls the routines of the library that Julia calls getrf from,
; and passes matrices and pivots as integers like Julia does.
; CHECK: define internal void @[[JL]](
; CHECK: call void @__enzyme_getrf_fwd_d_64__ejlstr_libblastrampoline_p0_p0_i64_p0_i64_i64_p0(ptr %m, ptr %n, i64 %Ai, ptr %lda, i64 %ipivi, i64 %"Ai'ipc", ptr %lda)
; CHECK: define internal void @__enzyme_getrf_fwd_d_64__ejlstr_libblastrampoline_p0_p0_i64_p0_i64_i64_p0(ptr {{[^,]*}} %m, ptr {{[^,]*}} %n, i64 %F, ptr {{[^,]*}} %ldf, i64 %ipiv, i64 %D, ptr {{[^,]*}} %ldd)
; CHECK: %[[JPANEL:.+]] = ptrtoint ptr %getrf.panel to i64
; CHECK: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %D, ptr %ldd, ptr %byref.one, ptr %byref.k, i64 %ipiv, ptr %byref.inc)
; CHECK: call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %byref.trans.N, ptr %byref.trans.N, ptr %byref.below, ptr %byref.nb, ptr %byref.nb, ptr %byref.fp.minus.one, i64 %F21, ptr %ldf, i64 %[[JPANEL]], ptr %byref.panel.ld, ptr %byref.fp.one, i64 %D21, ptr %ldd, i64 1, i64 1)
; CHECK-NEXT:   call void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr %byref.side.R, ptr %byref.uplo.U, ptr %byref.trans.N, ptr %byref.diag.N, ptr %byref.below, ptr %byref.nb, ptr %byref.fp.one, i64 %F11, ptr %ldf, i64 %D21, ptr %ldd, i64 1, i64 1, i64 1, i64 1)

; With the CBLAS interface the helper takes the layout, which it passes on and
; addresses the matrices according to, and flags are enum values.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @__enzyme_getrf_fwd_cblas_d_i32_i32_i32_p0_i32_p0_p0_i32(i32 %layout, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %ipiv, ptr %"A'", i32 %lda)
; CHECK: define internal void @__enzyme_getrf_fwd_cblas_d_i32_i32_i32_p0_i32_p0_p0_i32(i32 %layout, i32 %m, i32 %n, ptr {{[^,]*}} %F, i32 %ldf, ptr {{[^,]*}} %ipiv, ptr noalias {{[^,]*}} %D, i32 %ldd)
; CHECK: call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %D, i32 %ldd, i32 1, i32 %k, ptr %ipiv, i32 1)
; CHECK: %[[ROWMAJOR:.+]] = icmp eq i32 %layout, 101
; CHECK: %[[ROWSTRIDE:.+]] = select i1 %[[ROWMAJOR]], i64 %[[CLDF:.+]], i64 1
; CHECK: %[[COLSTRIDE:.+]] = select i1 %[[ROWMAJOR]], i64 1, i64 %[[CLDF]]
; CHECK: call void @cblas_dgemm(i32 %layout, i32 111, i32 111, i32 %below, i32 %nb, i32 %nb, double -1.000000e+00, ptr %F21, i32 %ldf, ptr %getrf.panel, i32 64, double 1.000000e+00, ptr %D21, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dtrsm(i32 %layout, i32 142, i32 121, i32 111, i32 131, i32 %below, i32 %nb, double 1.000000e+00, ptr %F11, i32 %ldf, ptr %D21, i32 %ldd)
; CHECK: call void @cblas_dgemm(i32 %layout, i32 111, i32 111, i32 %nb, i32 %beyond, i32 %nb, double -1.000000e+00, ptr %getrf.panel, i32 64, ptr %F12, i32 %ldf, double 1.000000e+00, ptr %D12, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dtrsm(i32 %layout, i32 141, i32 122, i32 111, i32 132, i32 %nb, i32 %beyond, double 1.000000e+00, ptr %F11, i32 %ldf, ptr %D12, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 111, i32 111, i32 %below, i32 %beyond, i32 %nb, double -1.000000e+00, ptr %D21, i32 %ldd, ptr %F12, i32 %ldf, double 1.000000e+00, ptr %D22, i32 %ldd)
; CHECK-NEXT:   call void @cblas_dgemm(i32 %layout, i32 111, i32 111, i32 %below, i32 %beyond, i32 %nb, double -1.000000e+00, ptr %F21, i32 %ldf, ptr %D12, i32 %ldd, double 1.000000e+00, ptr %D22, i32 %ldd)

; In split mode the helper reads the copy of the factors, of which the leading
; dimension is the number of rows, and that of the pivots.
; CHECK: define internal void @[[SPLIT]](ptr %m, ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %info, ptr %tapeArg)
; CHECK: %tape.ext.A = extractvalue { i64, i64, i64, ptr, ptr } %{{.+}}, 3
; CHECK-NEXT:   %tape.ext.ipiv = extractvalue { i64, i64, i64, ptr, ptr } %{{.+}}, 4
; CHECK: call void @__enzyme_getrf_fwd_d_64__p0_p0_p0_p0_p0_p0_p0(ptr %byref.m, ptr %byref.n, ptr %tape.ext.A, ptr %byref.m, ptr %tape.ext.ipiv, ptr %"A'", ptr %byref.lda)

; CHECK: attributes #[[HELPER]] = { {{.*}}noinline{{.*}} }
