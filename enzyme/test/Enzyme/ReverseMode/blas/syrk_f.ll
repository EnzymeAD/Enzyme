;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -S -enzyme-detect-readthrow=0 | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; dsyrk	(	character 	UPLO,
; character 	TRANS,
; integer 	N,
; integer 	K,
; double precision 	ALPHA,
; double precision, dimension(lda,*) 	A,
; integer 	LDA,
; double precision 	BETA,
; double precision, dimension(ldc,*) 	C,
; integer 	LDC
; )

declare void @dsyrk_64_(i8* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i64* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture readonly, i8* nocapture, i64* nocapture readonly, i64, i64) 

define void @f(i8* %C, i8* %A) {
entry:
  %uplo = alloca i8, align 1
  %trans = alloca i8, align 1
  %n = alloca i64, align 16
  %k = alloca i64, align 16
  %alpha = alloca double, align 16
  %alpha_p = bitcast double* %alpha to i8*
  %lda = alloca i64, align 16
  %beta = alloca double, align 16
  %beta_p = bitcast double* %beta to i8*
  %ldc = alloca i64, align 16
  store i8 85, i8* %uplo, align 1
  store i8 78, i8* %trans, align 1
  store i64 4, i64* %n, align 16
  store i64 8, i64* %k, align 16
  store double 1.000000e+00, double* %alpha, align 16
  store i64 4, i64* %lda, align 16
  store double 0.000000e+00, double* %beta
  store i64 4, i64* %ldc, align 16
  call void @dsyrk_64_(i8* %uplo, i8* %trans, i64* %n, i64* %k, i8* %alpha_p, i8* %A, i64* %lda, i8* %beta_p, i8* %C, i64* %ldc, i64 1, i64 1) 
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %C, i8* %dC, i8* %A, i8* %dA) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*)* @f, metadata !"enzyme_dup", i8* %C, i8* %dC, metadata !"enzyme_dup", i8* %A, i8* %dA)
  ret void
}

; CHECK: define internal void @diffef(i8* %C, i8* %"C'", i8* %A, i8* %"A'")
; CHECK: entry:
; CHECK-NEXT:   %byref.len.i = alloca i64, align 8
; CHECK-NEXT:   %byref.one.i = alloca i64, align 8
; CHECK-NEXT:   %byref.fp.half.i = alloca double, align 8
; CHECK-NEXT:   %byref.fp.two.i = alloca double, align 8
; CHECK-NEXT:   %byref.fp.one.i = alloca double, align 8
; CHECK-NEXT:   %byref.diag.inc.i = alloca i64, align 8
; CHECK-NEXT:   %byref.side.R.i = alloca i8, align 1
; CHECK-NEXT:   %byref.side.L.i = alloca i8, align 1
; CHECK-NEXT:   %ret = alloca double, align 8
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   %uplo = alloca i8, align 1
; CHECK-NEXT:   %trans = alloca i8, align 1
; CHECK-NEXT:   %n = alloca i64, align 16
; CHECK-NEXT:   %k = alloca i64, align 16
; CHECK-NEXT:   %alpha = alloca double, align 16
; CHECK-NEXT:   %alpha_p = bitcast double* %alpha to i8*
; CHECK-NEXT:   %lda = alloca i64, align 16
; CHECK-NEXT:   %beta = alloca double, align 16
; CHECK-NEXT:   %beta_p = bitcast double* %beta to i8*
; CHECK-NEXT:   %ldc = alloca i64, align 16
; CHECK-NEXT:   store i8 85, i8* %uplo, align 1
; CHECK-NEXT:   store i8 78, i8* %trans, align 1
; CHECK-NEXT:   store i64 4, i64* %n, align 16
; CHECK-NEXT:   store i64 8, i64* %k, align 16
; CHECK-NEXT:   store double 1.000000e+00, double* %alpha, align 16
; CHECK-NEXT:   store i64 4, i64* %lda, align 16
; CHECK-NEXT:   store double 0.000000e+00, double* %beta, align 8
; CHECK-NEXT:   store i64 4, i64* %ldc, align 16
; CHECK-NEXT:   call void @dsyrk_64_(i8* %uplo, i8* %trans, i64* %n, i64* %k, i8* %alpha_p, i8* %A, i64* %lda, i8* %beta_p, i8* %C, i64* %ldc, i64 1, i64 1)
; CHECK-NEXT:   br label %invertentry
; CHECK: invertentry:                                      ; preds = %entry
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 4
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:   %[[ls0:.+]] = bitcast double* %byref.fp.half.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ls0]])
; CHECK-NEXT:   %[[ls1:.+]] = bitcast double* %byref.fp.two.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ls1]])
; CHECK-NEXT:   %[[ls2:.+]] = bitcast double* %byref.fp.one.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ls2]])
; CHECK-NEXT:   %[[ls3:.+]] = bitcast i64* %byref.diag.inc.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ls3]])
; CHECK-NEXT:   call void @llvm.lifetime.start.p0i8(i64 1, i8* %byref.side.R.i)
; CHECK-NEXT:   call void @llvm.lifetime.start.p0i8(i64 1, i8* %byref.side.L.i)
; CHECK-NEXT:   %[[sn:.+]] = load i64, i64* %n, align 4
; CHECK-NEXT:   %[[sk:.+]] = load i64, i64* %k, align 4
; CHECK-NEXT:   %[[sn0:.+]] = icmp sle i64 %[[sn]], 0
; CHECK-NEXT:   %[[sk0:.+]] = icmp sle i64 %[[sk]], 0
; CHECK-NEXT:   %[[semp:.+]] = or i1 %[[sn0]], %[[sk0]]
; CHECK-NEXT:   br i1 %[[semp]], label %__enzyme_syrk_rev_a_d_64__p0_p0_p0_p0_p0_p0_p0_p0_p0_p0_p0.exit, label %work.i
; CHECK: work.i:
; CHECK-NEXT:   %[[sa:.+]] = load double, double* %alpha, align 8
; CHECK-NEXT:   %[[sa0:.+]] = fcmp oeq double %[[sa]], 0.000000e+00
; CHECK-NEXT:   br i1 %[[sa0]], label %__enzyme_syrk_rev_a_d_64__p0_p0_p0_p0_p0_p0_p0_p0_p0_p0_p0.exit, label %alpha.nz.i
; CHECK: alpha.nz.i:
; CHECK-NEXT:   %loaded.trans.i = load i8, i8* %trans, align 1
; CHECK-NEXT:   %[[st0:.+]] = icmp eq i8 %loaded.trans.i, 78
; CHECK-NEXT:   %[[st1:.+]] = icmp eq i8 %loaded.trans.i, 110
; CHECK-NEXT:   %[[st2:.+]] = or i1 %[[st1]], %[[st0]]
; CHECK-NEXT:   store i8 76, i8* %byref.side.L.i, align 1
; CHECK-NEXT:   store i8 82, i8* %byref.side.R.i, align 1
; CHECK-NEXT:   %side.i = select i1 %[[st2]], i8* %byref.side.L.i, i8* %byref.side.R.i
; CHECK-NEXT:   %symm.m.i = select i1 %[[st2]], i64* %n, i64* %k
; CHECK-NEXT:   %symm.n.i = select i1 %[[st2]], i64* %k, i64* %n
; CHECK-NEXT:   %[[sldc:.+]] = load i64, i64* %ldc, align 4
; CHECK-NEXT:   %diag.inc.i = add i64 %[[sldc]], 1
; CHECK-NEXT:   store i64 %diag.inc.i, i64* %byref.diag.inc.i, align 4
; CHECK-NEXT:   store double 1.000000e+00, double* %byref.fp.one.i, align 8
; CHECK-NEXT:   %fpcast.fp.one.i = bitcast double* %byref.fp.one.i to i8*
; CHECK-NEXT:   store double 2.000000e+00, double* %byref.fp.two.i, align 8
; CHECK-NEXT:   %fpcast.fp.two.i = bitcast double* %byref.fp.two.i to i8*
; CHECK-NEXT:   store double 5.000000e-01, double* %byref.fp.half.i, align 8
; CHECK-NEXT:   %fpcast.fp.half.i = bitcast double* %byref.fp.half.i to i8*
; CHECK-NEXT:   call void @dscal_64_(i64* %n, i8* %fpcast.fp.two.i, i8* %"C'", i64* %byref.diag.inc.i)
; CHECK-NEXT:   call void @dsymm_64_(i8* %side.i, i8* %uplo, i64* %symm.m.i, i64* %symm.n.i, i8* %alpha_p, i8* %"C'", i64* %ldc, i8* %A, i64* %lda, i8* %fpcast.fp.one.i, i8* %"A'", i64* %lda, i64 1, i64 1)
; CHECK-NEXT:   call void @dscal_64_(i64* %n, i8* %fpcast.fp.half.i, i8* %"C'", i64* %byref.diag.inc.i)
; CHECK-NEXT:   br label %__enzyme_syrk_rev_a_d_64__p0_p0_p0_p0_p0_p0_p0_p0_p0_p0_p0.exit
; CHECK: __enzyme_syrk_rev_a_d_64__p0_p0_p0_p0_p0_p0_p0_p0_p0_p0_p0.exit:
; CHECK-NEXT:   %[[le0:.+]] = bitcast double* %byref.fp.half.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[le0]])
; CHECK-NEXT:   %[[le1:.+]] = bitcast double* %byref.fp.two.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[le1]])
; CHECK-NEXT:   %[[le2:.+]] = bitcast double* %byref.fp.one.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[le2]])
; CHECK-NEXT:   %[[le3:.+]] = bitcast i64* %byref.diag.inc.i to i8*
; CHECK-NEXT:   call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[le3]])
; CHECK-NEXT:   call void @llvm.lifetime.end.p0i8(i64 1, i8* %byref.side.R.i)
; CHECK-NEXT:   call void @llvm.lifetime.end.p0i8(i64 1, i8* %byref.side.L.i)
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:  %[[ma0:.+]] = bitcast i64* %byref.len.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ma0]])
; CHECK-NEXT:  %[[ma1:.+]] = bitcast i64* %byref.one.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.start.p0i8(i64 8, i8* %[[ma1]])
; CHECK-NEXT:  %[[ma2:.+]] = load i64, i64* %n, align 4
; CHECK-NEXT:  %[[ma3:.+]] = icmp sle i64 %[[ma2]], 0
; CHECK-NEXT:  br i1 %[[ma3]], label %__enzyme_tri_mat_axpby_d_64__p0_p0_p0_p0_p0.exit, label %work.i2
; CHECK: work.i2:
; CHECK-NEXT:  %loaded.trans.i1 = load i8, i8* %uplo, align 1
; CHECK-NEXT:  %[[ma4:.+]] = icmp eq i8 %loaded.trans.i1, 76
; CHECK-NEXT:  %[[ma5:.+]] = icmp eq i8 %loaded.trans.i1, 108
; CHECK-NEXT:  %[[ma6:.+]] = or i1 %[[ma5]], %[[ma4]]
; CHECK-NEXT:  %[[ma7:.+]] = load i64, i64* %ldc, align 4
; CHECK-NEXT:  store i64 1, i64* %byref.one.i, align 4
; CHECK-NEXT:  %[[ma8:.+]] = load double, double* %beta, align 8
; CHECK-NEXT:  %[[ma9:.+]] = fcmp oeq double %[[ma8]], 0.000000e+00
; CHECK-NEXT:  br i1 %[[ma9]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: beta.zero.i:
; CHECK-NEXT:  br label %zero.i
; CHECK: beta.nonzero.i:
; CHECK-NEXT:  %[[ma10:.+]] = fcmp oeq double %[[ma8]], 1.000000e+00
; CHECK-NEXT:  br i1 %[[ma10]], label %__enzyme_tri_mat_axpby_d_64__p0_p0_p0_p0_p0.exit, label %beta.gen.i
; CHECK: beta.gen.i:
; CHECK-NEXT:  br label %loop.i
; CHECK: zero.i:
; CHECK-NEXT:  %zero.j.i = phi i64 [ 0, %beta.zero.i ], [ %zero.next.i, %zero.i ]
; CHECK-NEXT:  %[[ma11:.+]] = sub i64 %[[ma2]], %zero.j.i
; CHECK-NEXT:  %[[ma12:.+]] = add i64 %zero.j.i, 1
; CHECK-NEXT:  %len.i = select i1 %[[ma6]], i64 %[[ma11]], i64 %[[ma12]]
; CHECK-NEXT:  %shift.i = select i1 %[[ma6]], i64 %zero.j.i, i64 0
; CHECK-NEXT:  %[[ma13:.+]] = mul i64 %zero.j.i, %[[ma7]]
; CHECK-NEXT:  %[[ma14:.+]] = add i64 %shift.i, %[[ma13]]
; CHECK-NEXT:  %[[ma15:.+]] = bitcast i8* %"C'" to double*
; CHECK-NEXT:  %[[ma16:.+]] = getelementptr double, double* %[[ma15]], i64 %[[ma14]]
; CHECK-NEXT:  %[[ma17:.+]] = bitcast double* %[[ma16]] to i8*
; CHECK-NEXT:  %[[ma18:.+]] = mul i64 %len.i, 8
; CHECK-NEXT:  call void @llvm.memset.p0i8.i64(i8* %[[ma17]], i8 0, i64 %[[ma18]], i1 false)
; CHECK-NEXT:  %zero.next.i = add nuw nsw i64 %zero.j.i, 1
; CHECK-NEXT:  %[[ma19:.+]] = icmp eq i64 %zero.next.i, %[[ma2]]
; CHECK-NEXT:  br i1 %[[ma19]], label %zero.end.i, label %zero.i
; CHECK: zero.end.i:
; CHECK-NEXT:  br label %__enzyme_tri_mat_axpby_d_64__p0_p0_p0_p0_p0.exit
; CHECK: loop.i:
; CHECK-NEXT:  %loop.j.i = phi i64 [ 0, %beta.gen.i ], [ %loop.next.i, %loop.i ]
; CHECK-NEXT:  %[[ma20:.+]] = sub i64 %[[ma2]], %loop.j.i
; CHECK-NEXT:  %[[ma21:.+]] = add i64 %loop.j.i, 1
; CHECK-NEXT:  %len1.i = select i1 %[[ma6]], i64 %[[ma20]], i64 %[[ma21]]
; CHECK-NEXT:  %shift2.i = select i1 %[[ma6]], i64 %loop.j.i, i64 0
; CHECK-NEXT:  %[[ma22:.+]] = mul i64 %loop.j.i, %[[ma7]]
; CHECK-NEXT:  %[[ma23:.+]] = add i64 %shift2.i, %[[ma22]]
; CHECK-NEXT:  %[[ma24:.+]] = bitcast i8* %"C'" to double*
; CHECK-NEXT:  %[[ma25:.+]] = getelementptr double, double* %[[ma24]], i64 %[[ma23]]
; CHECK-NEXT:  %[[ma26:.+]] = bitcast double* %[[ma25]] to i8*
; CHECK-NEXT:  store i64 %len1.i, i64* %byref.len.i, align 4
; CHECK-NEXT:  call void @dscal_64_(i64* %byref.len.i, i8* %beta_p, i8* %[[ma26]], i64* %byref.one.i)
; CHECK-NEXT:  %loop.next.i = add nuw nsw i64 %loop.j.i, 1
; CHECK-NEXT:  %[[ma27:.+]] = icmp eq i64 %loop.next.i, %[[ma2]]
; CHECK-NEXT:  br i1 %[[ma27]], label %loop.end.i, label %loop.i
; CHECK: loop.end.i:
; CHECK-NEXT:  br label %__enzyme_tri_mat_axpby_d_64__p0_p0_p0_p0_p0.exit
; CHECK: __enzyme_tri_mat_axpby_d_64__p0_p0_p0_p0_p0.exit:
; CHECK-NEXT:  %[[ma28:.+]] = bitcast i64* %byref.len.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[ma28]])
; CHECK-NEXT:  %[[ma29:.+]] = bitcast i64* %byref.one.i to i8*
; CHECK-NEXT:  call void @llvm.lifetime.end.p0i8(i64 8, i8* %[[ma29]])
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
