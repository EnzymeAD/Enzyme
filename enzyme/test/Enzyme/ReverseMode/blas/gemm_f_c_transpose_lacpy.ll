;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-lapack-copy=1 -S -enzyme-detect-readthrow=0 | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-lapack-copy=1  -S -enzyme-detect-readthrow=0 | FileCheck %s

declare void @dgemm_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8*, i8* nocapture readonly, i8*, i8* nocapture readonly, i8* nocapture readonly, i8*, i8* nocapture readonly, i64, i64) 

define void @f(i8* %C, i8* %A, i8* %B) {
entry:
  %transa = alloca i8, align 1
  %transb = alloca i8, align 1
  %m = alloca i64, align 16
  %m_p = bitcast i64* %m to i8*
  %n = alloca i64, align 16
  %n_p = bitcast i64* %n to i8*
  %k = alloca i64, align 16
  %k_p = bitcast i64* %k to i8*
  %alpha = alloca double, align 16
  %alpha_p = bitcast double* %alpha to i8*
  %lda = alloca i64, align 16
  %lda_p = bitcast i64* %lda to i8*
  %ldb = alloca i64, align 16
  %ldb_p = bitcast i64* %ldb to i8*
  %beta = alloca double, align 16
  %beta_p = bitcast double* %beta to i8*
  %ldc = alloca i64, align 16
  %ldc_p = bitcast i64* %ldc to i8*
  store i8 84, i8* %transa, align 1
  store i8 78, i8* %transb, align 1
  store i64 4, i64* %m, align 16
  store i64 4, i64* %n, align 16
  store i64 8, i64* %k, align 16
  store double 1.000000e+00, double* %alpha, align 16
  store i64 4, i64* %lda, align 16
  store i64 8, i64* %ldb, align 16
  store double 0.000000e+00, double* %beta
  store i64 4, i64* %ldc, align 16
  call void @dgemm_64_(i8* %transa, i8* %transb, i8* %m_p, i8* %n_p, i8* %k_p, i8* %alpha_p, i8* %A, i8* %lda_p, i8* %B, i8* %ldb_p, i8* %beta_p, i8* %C, i8* %ldc_p, i64 1, i64 1) 
  %ptr = bitcast i8* %A to double*
  store double 0.0000000e+00, double* %ptr, align 8
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %C, i8* %dC, i8* %A, i8* %dA, i8* %B, i8* %dB) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %C, i8* %dC, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_dup", i8* %B, i8* %dB)
  ret void
}

; CHECK: define internal void @diffef(i8* %C, i8* %"C'", i8* %A, i8* %"A'", i8* %B, i8* %"B'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %byref.one.i = alloca i64, align 8
; CHECK-NEXT:   %byref.eff.inner.i = alloca i64, align 8
; CHECK-NEXT:   %[[byrefgarbage:.+]] = alloca i8
; CHECK-NEXT:   %byref.ld.min1 = alloca i64, align 8
; CHECK-NEXT:   %[[byrefgarbage2:.+]] = alloca i8
; CHECK-NEXT:   %[[ldmin1_a:.+]] = alloca i64, align 8
; CHECK-NEXT:   %ret = alloca double
; CHECK-NEXT:   %byref.int.one = alloca i64
; CHECK-NEXT:   %byref.transpose.transb = alloca i8
; CHECK-NEXT:   %[[ldmin1_b:.+]] = alloca i64, align 8
; CHECK-NEXT:   %[[ldmin1_c:.+]] = alloca i64, align 8
; CHECK-NEXT:   %byref.constant.fp.1.0 = alloca double, align 8
; CHECK-NEXT:   %byref.transpose.transa = alloca i8
; CHECK-NEXT:   %[[ldmin1_d:.+]] = alloca i64, align 8
; CHECK-NEXT:   %[[ldmin1_e:.+]] = alloca i64, align 8
; CHECK-NEXT:   %[[byref_fp_1_014:.+]] = alloca double, align 8
; CHECK-NEXT:   %transa = alloca i8, align 1
; CHECK-NEXT:   %transb = alloca i8, align 1
; CHECK-NEXT:   %m = alloca i64, align 16
; CHECK-NEXT:   %m_p = bitcast i64* %m to i8*
; CHECK-NEXT:   %n = alloca i64, align 16
; CHECK-NEXT:   %n_p = bitcast i64* %n to i8*
; CHECK-NEXT:   %k = alloca i64, align 16
; CHECK-NEXT:   %k_p = bitcast i64* %k to i8*
; CHECK-NEXT:   %alpha = alloca double, align 16
; CHECK-NEXT:   %alpha_p = bitcast double* %alpha to i8*
; CHECK-NEXT:   %lda = alloca i64, align 16
; CHECK-NEXT:   %lda_p = bitcast i64* %lda to i8*
; CHECK-NEXT:   %ldb = alloca i64, align 16
; CHECK-NEXT:   %ldb_p = bitcast i64* %ldb to i8*
; CHECK-NEXT:   %beta = alloca double, align 16
; CHECK-NEXT:   %beta_p = bitcast double* %beta to i8*
; CHECK-NEXT:   %ldc = alloca i64, align 16
; CHECK-NEXT:   %ldc_p = bitcast i64* %ldc to i8*
; CHECK-NEXT:   store i8 84, i8* %transa, align 1
; CHECK-NEXT:   store i8 78, i8* %transb, align 1
; CHECK-NEXT:   store i64 4, i64* %m, align 16
; CHECK-NEXT:   store i64 4, i64* %n, align 16
; CHECK-NEXT:   store i64 8, i64* %k, align 16
; CHECK-NEXT:   store double 1.000000e+00, double* %alpha, align 16
; CHECK-NEXT:   store i64 4, i64* %lda, align 16
; CHECK-NEXT:   store i64 8, i64* %ldb, align 16
; CHECK-NEXT:   store double 0.000000e+00, double* %beta
; CHECK-NEXT:   store i64 4, i64* %ldc, align 16
; CHECK-NEXT:   %loaded.trans = load i8, i8* %transa
; CHECK-DAG:   %[[i0:.+]] = icmp eq i8 %loaded.trans, 78
; CHECK-DAG:   %[[i1:.+]] = icmp eq i8 %loaded.trans, 110
; CHECK-NEXT:   %[[i2:.+]] = or i1 %[[i1]], %[[i0]]
; CHECK-NEXT:   %[[i3:.+]] = select i1 %[[i2]], i8* %m_p, i8* %k_p
; CHECK-NEXT:   %[[i4:.+]] = select i1 %[[i2]], i8* %k_p, i8* %m_p
; CHECK-NEXT:   %[[i5:.+]] = bitcast i8* %[[i3]] to i64*
; CHECK-NEXT:   %[[i7:.+]] = load i64, i64* %[[i5]]
; CHECK-NEXT:   %[[i6:.+]] = bitcast i8* %[[i4]] to i64*
; CHECK-NEXT:   %[[i8:.+]] = load i64, i64* %[[i6]]
; CHECK-NEXT:   %[[i9:.+]] = mul i64 %[[i7]], %[[i8]]
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %[[i9]], 8
; CHECK-NEXT:   %malloccall = tail call noalias nonnull i8* @malloc(i64 %mallocsize)
; CHECK-NEXT:   %cache.A = bitcast i8* %malloccall to double*
; CHECK-NEXT:   store i8 0, i8* %[[byrefgarbage]]
; CHECK-NEXT:   %[[c0:.+]] = bitcast i8* %[[i3]] to i64*
; CHECK-NEXT:   %[[c1:.+]] = load i64, i64* %[[c0]]
; CHECK-NEXT:   %[[c2:.+]] = icmp slt i64 %[[c1]], 1
; CHECK-NEXT:   %[[c3:.+]] = select i1 %[[c2]], i64 1, i64 %[[c1]]
; CHECK-NEXT:   store i64 %[[c3]], i64* %byref.ld.min1
; CHECK-NEXT:   %[[i3c:.+]] = bitcast i64* %byref.ld.min1 to i8*
; CHECK-NEXT:   call void @dlacpy_64_(i8* %[[byrefgarbage]], i8* %[[i3]], i8* %[[i4]], i8* %A, i8* %lda_p, double* %cache.A, i8* %[[i3c]], i64 1)
; CHECK-NEXT:   %[[loaded_t1:.+]] = load i8, i8* %transb
; CHECK-DAG:   %[[i10:.+]] = icmp eq i8 %[[loaded_t1]], 78
; CHECK-DAG:   %[[i11:.+]] = icmp eq i8 %[[loaded_t1]], 110
; CHECK-NEXT:   %[[i12:.+]] = or i1 %[[i11]], %[[i10]]
; CHECK-NEXT:   %[[i13:.+]] = select i1 %[[i12]], i8* %k_p, i8* %n_p
; CHECK-NEXT:   %[[i14:.+]] = select i1 %[[i12]], i8* %n_p, i8* %k_p
; CHECK-NEXT:   %[[i15:.+]] = bitcast i8* %[[i13]] to i64*
; CHECK-NEXT:   %[[i17:.+]] = load i64, i64* %[[i15]]
; CHECK-NEXT:   %[[i16:.+]] = bitcast i8* %[[i14]] to i64*
; CHECK-NEXT:   %[[i18:.+]] = load i64, i64* %[[i16]]
; CHECK-NEXT:   %[[i19:.+]] = mul i64 %[[i17]], %[[i18]]
; CHECK-NEXT:   %[[mallocsize1:.+]] = mul nuw nsw i64 %[[i19]], 8
; CHECK-NEXT:   %[[malloccall2:.+]] = tail call noalias nonnull i8* @malloc(i64 %[[mallocsize1]])
; CHECK-NEXT:   %cache.B = bitcast i8* %[[malloccall2]] to double*
; CHECK-NEXT:   store i8 0, i8* %[[byrefgarbage2]]
; CHECK-NEXT:   %[[c4:.+]] = bitcast i8* %[[i13]] to i64*
; CHECK-NEXT:   %[[c5:.+]] = load i64, i64* %[[c4]]
; CHECK-NEXT:   %[[c6:.+]] = icmp slt i64 %[[c5]], 1
; CHECK-NEXT:   %[[c7:.+]] = select i1 %[[c6]], i64 1, i64 %[[c5]]
; CHECK-NEXT:   store i64 %[[c7]], i64* %[[ldmin1_a]]
; CHECK-NEXT:   %[[i13c:.+]] = bitcast i64* %[[ldmin1_a]] to i8*
; CHECK-NEXT:   call void @dlacpy_64_(i8* %[[byrefgarbage2]], i8* %[[i13]], i8* %[[i14]], i8* %B, i8* %ldb_p, double* %cache.B, i8* %[[i13c]], i64 1)
; CHECK-NEXT:   call void @dgemm_64_(i8* %transa, i8* %transb, i8* %m_p, i8* %n_p, i8* %k_p, i8* %alpha_p, i8* %A, i8* %lda_p, i8* %B, i8* %ldb_p, i8* %beta_p, i8* %C, i8* %ldc_p, i64 1, i64 1)
; CHECK-NEXT:   %"ptr'ipc" = bitcast i8* %"A'" to double*
; CHECK-NEXT:   %ptr = bitcast i8* %A to double*
; CHECK-NEXT:   store double 0.000000e+00, double* %ptr, align 8, !alias.scope ![[scope:[0-9]+]], !noalias ![[noalias:[0-9]+]]
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:                                      ; preds = %entry
; CHECK-NEXT:   store double 0.000000e+00, double* %"ptr'ipc", align 8, !alias.scope ![[noalias]], !noalias ![[scope]]
; CHECK-NEXT:   %[[i24:.+]] = bitcast double* %cache.A to i8*
; CHECK-NEXT:   %[[i25:.+]] = bitcast double* %cache.B to i8*
; CHECK-NEXT:   store i64 1, i64* %byref.int.one
; CHECK-NEXT:   %ld.transb = load i8, i8* %transb
; CHECK-DAG:   %[[i34:.+]] = icmp eq i8 %ld.transb, 110
; CHECK-DAG:   %[[i35:.+]] = select i1 %[[i34]], i8 116, i8 78
; CHECK-DAG:   %[[i36:.+]] = icmp eq i8 %ld.transb, 78
; CHECK-DAG:   %[[i37:.+]] = select i1 %[[i36]], i8 84, i8 %[[i35]]
; CHECK-DAG:   %[[i38:.+]] = icmp eq i8 %ld.transb, 116
; CHECK-DAG:   %[[i39:.+]] = select i1 %[[i38]], i8 110, i8 %[[i37]]
; CHECK-DAG:   %[[i40:.+]] = icmp eq i8 %ld.transb, 84
; CHECK-DAG:   %[[i41:.+]] = select i1 %[[i40]], i8 78, i8 %[[i39]]
; CHECK-NEXT:   store i8 %[[i41]], i8* %byref.transpose.transb
; CHECK-NEXT:   %ld.row.trans = load i8, i8* %transa, align 1
; CHECK-NEXT:   %[[a38:.+]] = icmp eq i8 %ld.row.trans, 110
; CHECK-NEXT:   %[[a39:.+]] = icmp eq i8 %ld.row.trans, 78
; CHECK-NEXT:   %[[a40:.+]] = or i1 %[[a39]], %[[a38]]
; CHECK-NEXT:   %[[a41:.+]] = select i1 %[[a40]], i8* %transa, i8* %transb
; CHECK-NEXT:   %[[a42:.+]] = select i1 %[[a40]], i8* %byref.transpose.transb, i8* %transa
; CHECK-NEXT:   %[[a43:.+]] = select i1 %[[a40]], i8* %m_p, i8* %k_p
; CHECK-NEXT:   %[[a44:.+]] = select i1 %[[a40]], i8* %k_p, i8* %m_p
; CHECK-NEXT:   %[[loaded_t5:.+]] = load i8, i8* %transb
; CHECK-DAG:   %[[i40:.+]] = icmp eq i8 %[[loaded_t5]], 78
; CHECK-DAG:   %[[i41:.+]] = icmp eq i8 %[[loaded_t5]], 110
; CHECK-NEXT:   %[[i42:.+]] = or i1 %[[i41]], %[[i40]]
; CHECK-NEXT:   %[[i43:.+]] = select i1 %[[i42]], i8* %k_p, i8* %n_p
; CHECK-NEXT:   %[[c8:.+]] = bitcast i8* %[[i43]] to i64*
; CHECK-NEXT:   %[[c9:.+]] = load i64, i64* %[[c8]]
; CHECK-NEXT:   %[[c10:.+]] = icmp slt i64 %[[c9]], 1
; CHECK-NEXT:   %[[c11:.+]] = select i1 %[[c10]], i64 1, i64 %[[c9]]
; CHECK-NEXT:   store i64 %[[c11]], i64* %[[ldmin1_b]]
; CHECK-NEXT:   %[[i43c:.+]] = bitcast i64* %[[ldmin1_b]] to i8*
; CHECK-NEXT:   %[[loaded_t6:.+]] = load i8, i8* %transb, align 1
; CHECK-NEXT:   %[[a49:.+]] = icmp eq i8 %[[loaded_t6]], 78
; CHECK-NEXT:   %[[a50:.+]] = icmp eq i8 %[[loaded_t6]], 110
; CHECK-NEXT:   %[[a51:.+]] = or i1 %[[a50]], %[[a49]]
; CHECK-NEXT:   %[[a52:.+]] = select i1 %[[a51]], i8* %k_p, i8* %n_p
; CHECK-NEXT:   %[[c12:.+]] = bitcast i8* %[[a52]] to i64*
; CHECK-NEXT:   %[[c13:.+]] = load i64, i64* %[[c12]]
; CHECK-NEXT:   %[[c14:.+]] = icmp slt i64 %[[c13]], 1
; CHECK-NEXT:   %[[c15:.+]] = select i1 %[[c14]], i64 1, i64 %[[c13]]
; CHECK-NEXT:   store i64 %[[c15]], i64* %[[ldmin1_c]]
; CHECK-NEXT:   %[[a52c:.+]] = bitcast i64* %[[ldmin1_c]] to i8*
; CHECK-NEXT:   %[[ldrowt7:.+]] = load i8, i8* %transa, align 1
; CHECK-NEXT:   %[[a53:.+]] = icmp eq i8 %[[ldrowt7]], 110
; CHECK-NEXT:   %[[a54:.+]] = icmp eq i8 %[[ldrowt7]], 78
; CHECK-NEXT:   %[[a55:.+]] = or i1 %[[a54]], %[[a53]]
; CHECK-NEXT:   %[[a56:.+]] = select i1 %[[a55]], i8* %"C'", i8* %[[i25]]
; CHECK-NEXT:   %[[a57:.+]] = select i1 %[[a55]], i8* %ldc_p, i8* %[[i43c]]
; CHECK-NEXT:   %[[a58:.+]] = select i1 %[[a55]], i8* %[[i25]], i8* %"C'"
; CHECK-NEXT:   %[[a59:.+]] = select i1 %[[a55]], i8* %[[a52c]], i8* %ldc_p
; CHECK-NEXT:   store double 1.000000e+00, double* %byref.constant.fp.1.0, align 8
; CHECK-NEXT:   %fpcast.constant.fp.1.0 = bitcast double* %byref.constant.fp.1.0 to i8*
; CHECK-NEXT:   call void @dgemm_64_(i8* %[[a41]], i8* %[[a42]], i8* %[[a43]], i8* %[[a44]], i8* %n_p, i8* %alpha_p, i8* %[[a56]], i8* %[[a57]], i8* %[[a58]], i8* %[[a59]], i8* %fpcast.constant.fp.1.0, i8* %"A'", i8* %lda_p, i64 1, i64 1)
; CHECK-NEXT:   %ld.transa = load i8, i8* %transa
; CHECK-DAG:   %[[i26:.+]] = icmp eq i8 %ld.transa, 110
; CHECK-DAG:   %[[i27:.+]] = select i1 %[[i26]], i8 116, i8 78
; CHECK-DAG:   %[[i28:.+]] = icmp eq i8 %ld.transa, 78
; CHECK-DAG:   %[[i29:.+]] = select i1 %[[i28]], i8 84, i8 %[[i27]]
; CHECK-DAG:   %[[i30:.+]] = icmp eq i8 %ld.transa, 116
; CHECK-DAG:   %[[i31:.+]] = select i1 %[[i30]], i8 110, i8 %[[i29]]
; CHECK-DAG:   %[[i32:.+]] = icmp eq i8 %ld.transa, 84
; CHECK-DAG:   %[[i33:.+]] = select i1 %[[i32]], i8 78, i8 %[[i31]]
; CHECK-NEXT:   store i8 %[[i33]], i8* %byref.transpose.transa
; CHECK-NEXT:   %[[ld_row_trans10:.+]] = load i8, i8* %transb, align 1
; CHECK-NEXT:   %[[a60:.+]] = icmp eq i8 %[[ld_row_trans10]], 110
; CHECK-NEXT:   %[[a61:.+]] = icmp eq i8 %[[ld_row_trans10]], 78
; CHECK-NEXT:   %[[a62:.+]] = or i1 %[[a61]], %[[a60]]
; CHECK-NEXT:   %[[a63:.+]] = select i1 %[[a62]], i8* %byref.transpose.transa, i8* %transb
; CHECK-NEXT:   %[[a64:.+]] = select i1 %[[a62]], i8* %transb, i8* %transa
; CHECK-NEXT:   %[[a65:.+]] = select i1 %[[a62]], i8* %k_p, i8* %n_p
; CHECK-NEXT:   %[[a66:.+]] = select i1 %[[a62]], i8* %n_p, i8* %k_p
; CHECK-NEXT:   %[[cachedtrans2:.+]] = load i8, i8* %transa
; CHECK-DAG:   %[[i54:.+]] = icmp eq i8 %[[cachedtrans2]], 78
; CHECK-DAG:   %[[i55:.+]] = icmp eq i8 %[[cachedtrans2]], 110
; CHECK-NEXT:   %[[i56:.+]] = or i1 %[[i55]], %[[i54]]
; CHECK-NEXT:   %[[i57:.+]] = select i1 %[[i56]], i8* %m_p, i8* %k_p
; CHECK-NEXT:   %[[c16:.+]] = bitcast i8* %[[i57]] to i64*
; CHECK-NEXT:   %[[c17:.+]] = load i64, i64* %[[c16]]
; CHECK-NEXT:   %[[c18:.+]] = icmp slt i64 %[[c17]], 1
; CHECK-NEXT:   %[[c19:.+]] = select i1 %[[c18]], i64 1, i64 %[[c17]]
; CHECK-NEXT:   store i64 %[[c19]], i64* %[[ldmin1_d]]
; CHECK-NEXT:   %[[i57c:.+]] = bitcast i64* %[[ldmin1_d]] to i8*
; CHECK-NEXT:   %[[loaded_trans12:.+]] = load i8, i8* %transa, align 1
; CHECK-NEXT:   %[[a71:.+]] = icmp eq i8 %[[loaded_trans12]], 78
; CHECK-NEXT:   %[[a72:.+]] = icmp eq i8 %[[loaded_trans12]], 110
; CHECK-NEXT:   %[[a73:.+]] = or i1 %[[a72]], %[[a71]]
; CHECK-NEXT:   %[[a74:.+]] = select i1 %[[a73]], i8* %m_p, i8* %k_p
; CHECK-NEXT:   %[[c20:.+]] = bitcast i8* %[[a74]] to i64*
; CHECK-NEXT:   %[[c21:.+]] = load i64, i64* %[[c20]]
; CHECK-NEXT:   %[[c22:.+]] = icmp slt i64 %[[c21]], 1
; CHECK-NEXT:   %[[c23:.+]] = select i1 %[[c22]], i64 1, i64 %[[c21]]
; CHECK-NEXT:   store i64 %[[c23]], i64* %[[ldmin1_e]]
; CHECK-NEXT:   %[[a74c:.+]] = bitcast i64* %[[ldmin1_e]] to i8*
; CHECK-NEXT:   %[[ld_row_trans13:.+]] = load i8, i8* %transb, align 1
; CHECK-NEXT:   %[[a75:.+]] = icmp eq i8 %[[ld_row_trans13]], 110
; CHECK-NEXT:   %[[a76:.+]] = icmp eq i8 %[[ld_row_trans13]], 78
; CHECK-NEXT:   %[[a77:.+]] = or i1 %[[a76]], %[[a75]]
; CHECK-NEXT:   %[[a78:.+]] = select i1 %[[a77]], i8* %[[i24]], i8* %"C'"
; CHECK-NEXT:   %[[a79:.+]] = select i1 %[[a77]], i8* %[[a74c]], i8* %ldc_p
; CHECK-NEXT:   %[[a80:.+]] = select i1 %[[a77]], i8* %"C'", i8* %[[i24]]
; CHECK-NEXT:   %[[a81:.+]] = select i1 %[[a77]], i8* %ldc_p, i8* %[[i57c]]
; CHECK-NEXT:   store double 1.000000e+00, double* %[[byref_fp_1_014]], align 8
; CHECK-NEXT:   %[[fpcast_1_015:.+]] = bitcast double* %[[byref_fp_1_014]] to i8*
; CHECK-NEXT:   call void @dgemm_64_(i8* %[[a63]], i8* %[[a64]], i8* %[[a65]], i8* %[[a66]], i8* %m_p, i8* %alpha_p, i8* %[[a78]], i8* %[[a79]], i8* %[[a80]], i8* %[[a81]], i8* %[[fpcast_1_015]], i8* %"B'", i8* %ldb_p, i64 1, i64 1)
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:  %[[ma0:.+]] = bitcast i64* %byref.one.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ma0]])
; CHECK-NEXT:  %[[ma1:.+]] = bitcast i64* %byref.eff.inner.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ma1]])
; CHECK-NEXT:  %[[ma2:.+]] = load i64, i64* %m, align 4
; CHECK-NEXT:  %[[ma3:.+]] = load i64, i64* %n, align 4
; CHECK-NEXT:  %[[ma4:.+]] = icmp sle i64 %[[ma2]], 0
; CHECK-NEXT:  %[[ma5:.+]] = icmp sle i64 %[[ma3]], 0
; CHECK-NEXT:  %[[ma6:.+]] = or i1 %[[ma4]], %[[ma5]]
; CHECK-NEXT:  br i1 %[[ma6]], label %__enzyme_mat_axpby_d_64__p0_p0_p0_p0_p0.exit, label %work.i
; CHECK: work.i:
; CHECK-NEXT:  %[[ma7:.+]] = load i64, i64* %ldc, align 4
; CHECK-NEXT:  %[[ma8:.+]] = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %[[ma2]], i64 %[[ma3]])
; CHECK-NEXT:  %[[ma9:.+]] = extractvalue { i64, i1 } %[[ma8]], 0
; CHECK-NEXT:  %[[ma10:.+]] = extractvalue { i64, i1 } %[[ma8]], 1
; CHECK-NEXT:  %[[ma11:.+]] = xor i1 %[[ma10]], true
; CHECK-NEXT:  %[[ma12:.+]] = icmp eq i64 %[[ma7]], %[[ma2]]
; CHECK-NEXT:  %[[ma13:.+]] = and i1 %[[ma11]], %[[ma12]]
; CHECK-NEXT:  %eff.inner.i = select i1 %[[ma13]], i64 %[[ma9]], i64 %[[ma2]]
; CHECK-NEXT:  %eff.outer.i = select i1 %[[ma13]], i64 1, i64 %[[ma3]]
; CHECK-NEXT:  %eff.inner.y.i = select i1 %[[ma13]], i64 %[[ma9]], i64 %[[ma2]]
; CHECK-NEXT:  %eff.outer.y.i = select i1 %[[ma13]], i64 1, i64 %[[ma3]]
; CHECK-NEXT:  store i64 %eff.inner.i, i64* %byref.eff.inner.i, align 4
; CHECK-NEXT:  %[[ma14:.+]] = bitcast i64* %byref.eff.inner.i to i8*
; CHECK-NEXT:  store i64 1, i64* %byref.one.i, align 4
; CHECK-NEXT:  %[[ma15:.+]] = bitcast i64* %byref.one.i to i8*
; CHECK-NEXT:  %[[ma16:.+]] = load double, double* %beta, align 8
; CHECK-NEXT:  %[[ma17:.+]] = fcmp oeq double %[[ma16]], 0.000000e+00
; CHECK-NEXT:  br i1 %[[ma17]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: beta.zero.i:
; CHECK-NEXT:  %[[ma18:.+]] = mul i64 %eff.inner.y.i, 8
; CHECK-NEXT:  br label %zero.i
; CHECK: beta.nonzero.i:
; CHECK-NEXT:  %[[ma19:.+]] = fcmp oeq double %[[ma16]], 1.000000e+00
; CHECK-NEXT:  br i1 %[[ma19]], label %__enzyme_mat_axpby_d_64__p0_p0_p0_p0_p0.exit, label %beta.gen.i
; CHECK: beta.gen.i:
; CHECK-NEXT:  br label %loop.i
; CHECK: zero.i:
; CHECK-NEXT:  %zero.j.i = phi i64 [ 0, %beta.zero.i ], [ %zero.next.i, %zero.i ]
; CHECK-NEXT:  %[[ma20:.+]] = mul i64 %zero.j.i, %[[ma7]]
; CHECK-NEXT:  %[[ma21:.+]] = bitcast i8* %"C'" to double*
; CHECK-NEXT:  %[[ma22:.+]] = getelementptr double, double* %[[ma21]], i64 %[[ma20]]
; CHECK-NEXT:  %[[ma23:.+]] = bitcast double* %[[ma22]] to i8*
; CHECK-NEXT:  call void @llvm.memset.p0i8.i64(i8* %[[ma23]], i8 0, i64 %[[ma18]], i1 false)
; CHECK-NEXT:  %zero.next.i = add nuw nsw i64 %zero.j.i, 1
; CHECK-NEXT:  %[[ma24:.+]] = icmp eq i64 %zero.next.i, %eff.outer.y.i
; CHECK-NEXT:  br i1 %[[ma24]], label %zero.end.i, label %zero.i
; CHECK: zero.end.i:
; CHECK-NEXT:  br label %__enzyme_mat_axpby_d_64__p0_p0_p0_p0_p0.exit
; CHECK: loop.i:
; CHECK-NEXT:  %loop.j.i = phi i64 [ 0, %beta.gen.i ], [ %loop.next.i, %loop.i ]
; CHECK-NEXT:  %[[ma25:.+]] = mul i64 %loop.j.i, %[[ma7]]
; CHECK-NEXT:  %[[ma26:.+]] = bitcast i8* %"C'" to double*
; CHECK-NEXT:  %[[ma27:.+]] = getelementptr double, double* %[[ma26]], i64 %[[ma25]]
; CHECK-NEXT:  %[[ma28:.+]] = bitcast double* %[[ma27]] to i8*
; CHECK-NEXT:  call void @dscal_64_(i8* %[[ma14]], i8* %beta_p, i8* %[[ma28]], i8* %[[ma15]])
; CHECK-NEXT:  %loop.next.i = add nuw nsw i64 %loop.j.i, 1
; CHECK-NEXT:  %[[ma29:.+]] = icmp eq i64 %loop.next.i, %eff.outer.i
; CHECK-NEXT:  br i1 %[[ma29]], label %loop.end.i, label %loop.i
; CHECK: loop.end.i:
; CHECK-NEXT:  br label %__enzyme_mat_axpby_d_64__p0_p0_p0_p0_p0.exit
; CHECK: __enzyme_mat_axpby_d_64__p0_p0_p0_p0_p0.exit:
; CHECK-NEXT:  %[[ma30:.+]] = bitcast i64* %byref.one.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[ma30]])
; CHECK-NEXT:  %[[ma31:.+]] = bitcast i64* %byref.eff.inner.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[ma31]])
; CHECK-NEXT:   %[[free1:.+]] = bitcast double* %cache.A to i8*
; CHECK-NEXT:   tail call void @free(i8* nonnull %[[free1]])
; CHECK-NEXT:   %[[free2:.+]] = bitcast double* %cache.B to i8*
; CHECK-NEXT:   tail call void @free(i8* nonnull %[[free2]])
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
