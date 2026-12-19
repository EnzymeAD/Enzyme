; RUN: if [ %llvmver -lt 16 ] && [ %llvmver -ge 14 ] ; then %opt < %s %loadEnzyme -opaque-pointers -enzyme -enzyme-preopt=false -mem2reg -early-cse -instsimplify -jump-threading -adce -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 14 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme,function(mem2reg,early-cse,instsimplify,jump-threading,adce)" -enzyme-preopt=false -S | FileCheck %s ; fi

; ModuleID = '../examples/big/big_inlined_correctness.cpp'
source_filename = "../examples/big/big_inlined_correctness.cpp"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Prod = type { ptr, double }

declare i32 @dgemm_(ptr nocapture noundef readonly %transa_t, ptr nocapture noundef readonly %transb_t, ptr nocapture noundef readonly %m, ptr nocapture noundef readonly %n, ptr nocapture noundef readonly %k, ptr nocapture noundef readonly %alpha, ptr nocapture noundef readonly %a, ptr nocapture noundef readonly %lda, ptr nocapture noundef readonly %b, ptr nocapture noundef readonly %ldb, ptr nocapture noundef readonly %beta, ptr nocapture noundef %c, ptr nocapture noundef readonly %ldc, i32, i32)

; Function Attrs: mustprogress noinline nounwind uwtable
define dso_local void @_Z3mulR4ProdPd(ptr nocapture noundef nonnull align 8 dereferenceable(16) %P, ptr noalias nocapture noundef readonly %rhs) {
entry:
  %N = alloca i8, align 1
  %ten = alloca i32, align 4
  %one = alloca double, align 8
  %zero = alloca double, align 8
  %calloc = call dereferenceable_or_null(32) ptr @calloc(i64 1, i64 32)
  store i8 78, ptr %N, align 1
  store i32 2, ptr %ten, align 4
  store double 1.000000e+00, ptr %one, align 8
  store double 0.000000e+00, ptr %zero, align 8
  %call1 = call i32 @dgemm_(ptr noundef nonnull %N, ptr noundef nonnull %N, ptr noundef nonnull %ten, ptr noundef nonnull %ten, ptr noundef nonnull %ten, ptr noundef nonnull %one, ptr noundef %rhs, ptr noundef nonnull %ten, ptr noundef %rhs, ptr noundef nonnull %ten, ptr noundef nonnull %one, ptr noundef %calloc, ptr noundef nonnull %ten, i32 1, i32 1)
  %0 = load ptr, ptr %P, align 8
  %call2 = call i32 @dgemm_(ptr noundef nonnull %N, ptr noundef nonnull %N, ptr noundef nonnull %ten, ptr noundef nonnull %ten, ptr noundef nonnull %ten, ptr noundef nonnull %one, ptr noundef %calloc, ptr noundef nonnull %ten, ptr noundef %rhs, ptr noundef nonnull %ten, ptr noundef nonnull %zero, ptr noundef %0, ptr noundef nonnull %ten, i32 1, i32 1)
  %alpha = getelementptr inbounds %struct.Prod, ptr %P, i64 0, i32 1
  store double 0.000000e+00, ptr %alpha, align 8
  ret void
}

declare noalias ptr @malloc(i64)

; Function Attrs: mustprogress nounwind uwtable
define dso_local double @_Z8simulatePd(ptr nocapture noundef readonly %P) {
entry:
  %M = alloca %struct.Prod, align 8
  %call = tail call noalias dereferenceable_or_null(32) ptr @malloc(i64 noundef 32) 
  store ptr %call, ptr %M, align 8
  %alpha = getelementptr inbounds %struct.Prod, ptr %M, i64 0, i32 1
  store double 1.000000e+00, ptr %alpha, align 8
  call void @_Z3mulR4ProdPd(ptr noundef nonnull align 8 dereferenceable(16) %M, ptr noundef %P)
  %0 = load ptr, ptr %M, align 8
  %1 = load double, ptr %0, align 8
  ret double %1
}

define void @caller(ptr %A, ptr %Adup) {
entry:
  call void (...) @_Z17__enzyme_autodiffz(ptr noundef nonnull @_Z8simulatePd, metadata !"enzyme_dup", ptr noundef nonnull %A, ptr noundef nonnull %Adup)
  ret void
}

declare void @_Z17__enzyme_autodiffz(...) 

declare noalias noundef ptr @calloc(i64 noundef, i64 noundef)

; we must actually save or set the matmul
; CHECK: define internal void @diffe_Z3mulR4ProdPd(ptr nocapture align 8 %P, ptr nocapture align 8 %"P'", ptr noalias nocapture readonly %rhs, ptr nocapture %"rhs'", { ptr, ptr, ptr } %tapeArg)
; CHECK-NEXT: invertentry:
; CHECK-NEXT:   %[[byref_one2:byref.one.i[0-9]+]] = alloca i32, align 4
; CHECK-NEXT:   %[[byref_eff2:byref.eff.inner.i[0-9]+]] = alloca i32, align 4
; CHECK-NEXT:   %byref.one.i = alloca i32, align 4
; CHECK-NEXT:   %byref.eff.inner.i = alloca i32, align 4
; CHECK-NEXT:   %byref.transpose.transb = alloca i8, align 1
; CHECK-NEXT:   %byref.constant.fp.1.0 = alloca double, align 8
; CHECK-NEXT:   %byref.transpose.transa = alloca i8, align 1
; CHECK-NEXT:   %byref.constant.fp.1.04 = alloca double, align 8
; CHECK-NEXT:   %[[v_byref_transpose_transb10:byref.transpose.transb[0-9]*]] = alloca i8, align 1
; CHECK-NEXT:   %[[v_byref_constant_fp_1_013:byref.constant.fp.1.[0-9]*]] = alloca double, align 8
; CHECK-NEXT:   %[[v_byref_transpose_transa15:byref.transpose.transa[0-9]*]] = alloca i8, align 1
; CHECK-NEXT:   %[[v_byref_constant_fp_1_018:byref.constant.fp.1.[0-9]*]] = alloca double, align 8
; CHECK-NEXT:   %malloccall3 = alloca double, i64 1, align 8
; CHECK-NEXT:   %malloccall = alloca i8, i64 1, align 1
; CHECK-NEXT:   %malloccall2 = alloca double, i64 1, align 8
; CHECK-NEXT:   %malloccall1 = alloca i32, i64 1, align 4
; CHECK-NEXT:   %"calloc'mi" = extractvalue { ptr, ptr, ptr } %tapeArg, 1
; CHECK-NEXT:   %calloc = extractvalue { ptr, ptr, ptr } %tapeArg, 2
; CHECK-NEXT:   store i8 78, ptr %malloccall, align 1
; CHECK-NEXT:   store i32 2, ptr %malloccall1, align 4
; CHECK-NEXT:   store double 1.000000e+00, ptr %malloccall2, align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr %malloccall3, align 8
; CHECK-NEXT:   %"'il_phi" = extractvalue { ptr, ptr, ptr } %tapeArg, 0
; CHECK-NEXT:   %"alpha'ipg" = getelementptr inbounds %struct.Prod, ptr %"P'", i64 0, i32 1
; CHECK-NEXT:   store double 0.000000e+00, ptr %"alpha'ipg", align 8
; CHECK-NEXT:   %ld.transb = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i2:.+]] = icmp eq i8 %ld.transb, 110
; CHECK-NEXT:   %[[i3:.+]] = select i1 %[[i2]], i8 116, i8 78
; CHECK-NEXT:   %[[i4:.+]] = icmp eq i8 %ld.transb, 78
; CHECK-NEXT:   %[[i5:.+]] = select i1 %[[i4]], i8 84, i8 %[[i3]]
; CHECK-NEXT:   %[[i6:.+]] = icmp eq i8 %ld.transb, 116
; CHECK-NEXT:   %[[i7:.+]] = select i1 %[[i6]], i8 110, i8 %[[i5]]
; CHECK-NEXT:   %[[i8:.+]] = icmp eq i8 %ld.transb, 84
; CHECK-NEXT:   %[[i9:.+]] = select i1 %[[i8]], i8 78, i8 %[[i7]]
; CHECK-NEXT:   store i8 %[[i9]], ptr %byref.transpose.transb, align 1
; CHECK-NEXT:   %ld.row.trans = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i10:.+]] = icmp eq i8 %ld.row.trans, 110
; CHECK-NEXT:   %[[i11:.+]] = icmp eq i8 %ld.row.trans, 78
; CHECK-NEXT:   %[[i12:.+]] = or i1 %[[i11]], %[[i10]]
; CHECK-NEXT:   %[[i13:.+]] = select i1 %[[i12]], ptr %byref.transpose.transb, ptr %malloccall
; CHECK-NEXT:   %[[i14:.+]] = select i1 %[[i12]], ptr %"'il_phi", ptr %rhs
; CHECK-NEXT:   %[[i15:.+]] = select i1 %[[i12]], ptr %rhs, ptr %"'il_phi"
; CHECK-NEXT:   store double 1.000000e+00, ptr %byref.constant.fp.1.0, align 8
; CHECK-NEXT:   call void @dgemm_(ptr %malloccall, ptr %[[i13]], ptr %malloccall1, ptr %malloccall1, ptr %malloccall1, ptr %malloccall2, ptr %[[i14]], ptr %malloccall1, ptr %[[i15]], ptr %malloccall1, ptr %byref.constant.fp.1.0, ptr %"calloc'mi", ptr %malloccall1, i32 1, i32 1)
; CHECK-NEXT:   %ld.transa = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i16:.+]] = icmp eq i8 %ld.transa, 110
; CHECK-NEXT:   %[[i17:.+]] = select i1 %[[i16]], i8 116, i8 78
; CHECK-NEXT:   %[[i18:.+]] = icmp eq i8 %ld.transa, 78
; CHECK-NEXT:   %[[i19:.+]] = select i1 %[[i18]], i8 84, i8 %[[i17]]
; CHECK-NEXT:   %[[i20:.+]] = icmp eq i8 %ld.transa, 116
; CHECK-NEXT:   %[[i21:.+]] = select i1 %[[i20]], i8 110, i8 %[[i19]]
; CHECK-NEXT:   %[[i22:.+]] = icmp eq i8 %ld.transa, 84
; CHECK-NEXT:   %[[i23:.+]] = select i1 %[[i22]], i8 78, i8 %[[i21]]
; CHECK-NEXT:   store i8 %[[i23]], ptr %byref.transpose.transa, align 1
; CHECK-NEXT:   %ld.row.trans2 = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i24:.+]] = icmp eq i8 %ld.row.trans2, 110
; CHECK-NEXT:   %[[i25:.+]] = icmp eq i8 %ld.row.trans2, 78
; CHECK-NEXT:   %[[i26:.+]] = or i1 %[[i25]], %[[i24]]
; CHECK-NEXT:   %[[i27:.+]] = select i1 %[[i26]], ptr %byref.transpose.transa, ptr %malloccall
; CHECK-NEXT:   %[[i28:.+]] = select i1 %[[i26]], ptr %calloc, ptr %"'il_phi"
; CHECK-NEXT:   %[[i29:.+]] = select i1 %[[i26]], ptr %"'il_phi", ptr %calloc
; CHECK-NEXT:   store double 1.000000e+00, ptr %byref.constant.fp.1.04, align 8
; CHECK-NEXT:   call void @dgemm_(ptr %[[i27]], ptr %malloccall, ptr %malloccall1, ptr %malloccall1, ptr %malloccall1, ptr %malloccall2, ptr %[[i28]], ptr %malloccall1, ptr %[[i29]], ptr %malloccall1, ptr %byref.constant.fp.1.04, ptr %"rhs'", ptr %malloccall1, i32 1, i32 1)
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:   call void @llvm.lifetime.start.p0(i64 4, ptr %byref.one.i)
; CHECK-NEXT:   call void @llvm.lifetime.start.p0(i64 4, ptr %byref.eff.inner.i)
; CHECK-NEXT:   %[[m1:.+]] = load i32, ptr %malloccall1, align 4
; CHECK-NEXT:   %[[m1e:.+]] = icmp sle i32 %[[m1]], 0
; CHECK-NEXT:   br i1 %[[m1e]], label %__enzyme_mat_axpby_d__p0_p0_p0_p0_p0.exit, label %work.i
; CHECK: work.i:
; CHECK-NEXT:   %[[sm1:.+]] = call { i32, i1 } @llvm.smul.with.overflow.i32(i32 %[[m1]], i32 %[[m1]])
; CHECK-NEXT:   %[[tot1:.+]] = extractvalue { i32, i1 } %[[sm1]], 0
; CHECK-NEXT:   %[[ovf1:.+]] = extractvalue { i32, i1 } %[[sm1]], 1
; CHECK-NEXT:   %[[fit1:.+]] = xor i1 %[[ovf1]], true
; CHECK-NEXT:   %eff.inner.i = select i1 %[[fit1]], i32 %[[tot1]], i32 %[[m1]]
; CHECK-NEXT:   %eff.outer.i = select i1 %[[fit1]], i32 1, i32 %[[m1]]
; CHECK-NEXT:   store i32 %eff.inner.i, ptr %byref.eff.inner.i, align 4
; CHECK-NEXT:   store i32 1, ptr %byref.one.i, align 4
; CHECK-NEXT:   %[[b1:.+]] = load double, ptr %malloccall3, align 8
; CHECK-NEXT:   %[[bz1:.+]] = fcmp oeq double %[[b1]], 0.000000e+00
; CHECK-NEXT:   br i1 %[[bz1]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: beta.zero.i:
; CHECK-NEXT:   %[[zx1:.+]] = zext i32 %eff.inner.i to i64
; CHECK-NEXT:   %[[rb1:.+]] = mul i64 %[[zx1]], 8
; CHECK-NEXT:   br label %zero.i
; CHECK: beta.nonzero.i:
; CHECK-NEXT:   %[[bo1:.+]] = fcmp oeq double %[[b1]], 1.000000e+00
; CHECK-NEXT:   br i1 %[[bo1]], label %__enzyme_mat_axpby_d__p0_p0_p0_p0_p0.exit, label %beta.gen.i
; CHECK: beta.gen.i:
; CHECK-NEXT:   br label %loop.i
; CHECK: zero.i:
; CHECK-NEXT:   %zero.j.i = phi i32 [ 0, %beta.zero.i ], [ %zero.next.i, %zero.i ]
; CHECK-NEXT:   %[[zms1:.+]] = sext i32 %[[m1]] to i64
; CHECK-NEXT:   %[[zjs1:.+]] = sext i32 %zero.j.i to i64
; CHECK-NEXT:   %[[zo1:.+]] = mul i64 %[[zjs1]], %[[zms1]]
; CHECK-NEXT:   %[[zp1:.+]] = getelementptr double, ptr %"'il_phi", i64 %[[zo1]]
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %[[zp1]], i8 0, i64 %[[rb1]], i1 false)
; CHECK-NEXT:   %zero.next.i = add nuw nsw i32 %zero.j.i, 1
; CHECK-NEXT:   %[[zd1:.+]] = icmp eq i32 %zero.next.i, %eff.outer.i
; CHECK-NEXT:   br i1 %[[zd1]], label %__enzyme_mat_axpby_d__p0_p0_p0_p0_p0.exit, label %zero.i
; CHECK: loop.i:
; CHECK-NEXT:   %loop.j.i = phi i32 [ 0, %beta.gen.i ], [ %loop.next.i, %loop.i ]
; CHECK-NEXT:   %[[lms1:.+]] = sext i32 %[[m1]] to i64
; CHECK-NEXT:   %[[ljs1:.+]] = sext i32 %loop.j.i to i64
; CHECK-NEXT:   %[[lo1:.+]] = mul i64 %[[ljs1]], %[[lms1]]
; CHECK-NEXT:   %[[lp1:.+]] = getelementptr double, ptr %"'il_phi", i64 %[[lo1]]
; CHECK-NEXT:   call void @dscal_(ptr %byref.eff.inner.i, ptr %malloccall3, ptr %[[lp1]], ptr %byref.one.i)
; CHECK-NEXT:   %loop.next.i = add nuw nsw i32 %loop.j.i, 1
; CHECK-NEXT:   %[[ld1:.+]] = icmp eq i32 %loop.next.i, %eff.outer.i
; CHECK-NEXT:   br i1 %[[ld1]], label %__enzyme_mat_axpby_d__p0_p0_p0_p0_p0.exit, label %loop.i
; CHECK: __enzyme_mat_axpby_d__p0_p0_p0_p0_p0.exit:
; CHECK-NEXT:   call void @llvm.lifetime.end.p0(i64 4, ptr %byref.one.i)
; CHECK-NEXT:   call void @llvm.lifetime.end.p0(i64 4, ptr %byref.eff.inner.i)
; CHECK-NEXT:   %[[v_ld_transb9:ld.transb[0-9]*]] = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i30:.+]] = icmp eq i8 %[[v_ld_transb9]], 110
; CHECK-NEXT:   %[[i31:.+]] = select i1 %[[i30]], i8 116, i8 78
; CHECK-NEXT:   %[[i32:.+]] = icmp eq i8 %[[v_ld_transb9]], 78
; CHECK-NEXT:   %[[i33:.+]] = select i1 %[[i32]], i8 84, i8 %[[i31]]
; CHECK-NEXT:   %[[i34:.+]] = icmp eq i8 %[[v_ld_transb9]], 116
; CHECK-NEXT:   %[[i35:.+]] = select i1 %[[i34]], i8 110, i8 %[[i33]]
; CHECK-NEXT:   %[[i36:.+]] = icmp eq i8 %[[v_ld_transb9]], 84
; CHECK-NEXT:   %[[i37:.+]] = select i1 %[[i36]], i8 78, i8 %[[i35]]
; CHECK-NEXT:   store i8 %[[i37]], ptr %[[v_byref_transpose_transb10]], align 1
; CHECK-NEXT:   %[[v_ld_row_trans11:ld.row.trans[0-9]*]] = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i38:.+]] = icmp eq i8 %[[v_ld_row_trans11]], 110
; CHECK-NEXT:   %[[i39:.+]] = icmp eq i8 %[[v_ld_row_trans11]], 78
; CHECK-NEXT:   %[[i40:.+]] = or i1 %[[i39]], %[[i38]]
; CHECK-NEXT:   %[[i41:.+]] = select i1 %[[i40]], ptr %[[v_byref_transpose_transb10]], ptr %malloccall
; CHECK-NEXT:   %[[i42:.+]] = select i1 %[[i40]], ptr %"calloc'mi", ptr %rhs
; CHECK-NEXT:   %[[i43:.+]] = select i1 %[[i40]], ptr %rhs, ptr %"calloc'mi"
; CHECK-NEXT:   store double 1.000000e+00, ptr %[[v_byref_constant_fp_1_013]], align 8
; CHECK-NEXT:   call void @dgemm_(ptr %malloccall, ptr %[[i41]], ptr %malloccall1, ptr %malloccall1, ptr %malloccall1, ptr %malloccall2, ptr %[[i42]], ptr %malloccall1, ptr %[[i43]], ptr %malloccall1, ptr %[[v_byref_constant_fp_1_013]], ptr %"rhs'", ptr %malloccall1, i32 1, i32 1)
; CHECK-NEXT:   %[[v_ld_transa14:ld.transa[0-9]*]] = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i44:.+]] = icmp eq i8 %[[v_ld_transa14]], 110
; CHECK-NEXT:   %[[i45:.+]] = select i1 %[[i44]], i8 116, i8 78
; CHECK-NEXT:   %[[i46:.+]] = icmp eq i8 %[[v_ld_transa14]], 78
; CHECK-NEXT:   %[[i47:.+]] = select i1 %[[i46]], i8 84, i8 %[[i45]]
; CHECK-NEXT:   %[[i48:.+]] = icmp eq i8 %[[v_ld_transa14]], 116
; CHECK-NEXT:   %[[i49:.+]] = select i1 %[[i48]], i8 110, i8 %[[i47]]
; CHECK-NEXT:   %[[i50:.+]] = icmp eq i8 %[[v_ld_transa14]], 84
; CHECK-NEXT:   %[[i51:.+]] = select i1 %[[i50]], i8 78, i8 %[[i49]]
; CHECK-NEXT:   store i8 %[[i51]], ptr %[[v_byref_transpose_transa15]], align 1
; CHECK-NEXT:   %[[v_ld_row_trans16:ld.row.trans[0-9]*]] = load i8, ptr %malloccall, align 1
; CHECK-NEXT:   %[[i52:.+]] = icmp eq i8 %[[v_ld_row_trans16]], 110
; CHECK-NEXT:   %[[i53:.+]] = icmp eq i8 %[[v_ld_row_trans16]], 78
; CHECK-NEXT:   %[[i54:.+]] = or i1 %[[i53]], %[[i52]]
; CHECK-NEXT:   %[[i55:.+]] = select i1 %[[i54]], ptr %[[v_byref_transpose_transa15]], ptr %malloccall
; CHECK-NEXT:   %[[i56:.+]] = select i1 %[[i54]], ptr %rhs, ptr %"calloc'mi"
; CHECK-NEXT:   %[[i57:.+]] = select i1 %[[i54]], ptr %"calloc'mi", ptr %rhs
; CHECK-NEXT:   store double 1.000000e+00, ptr %[[v_byref_constant_fp_1_018]], align 8
; CHECK-NEXT:   call void @dgemm_(ptr %[[i55]], ptr %malloccall, ptr %malloccall1, ptr %malloccall1, ptr %malloccall1, ptr %malloccall2, ptr %[[i56]], ptr %malloccall1, ptr %[[i57]], ptr %malloccall1, ptr %[[v_byref_constant_fp_1_018]], ptr %"rhs'", ptr %malloccall1, i32 1, i32 1)
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:   call void @llvm.lifetime.start.p0(i64 4, ptr %[[byref_one2]])
; CHECK-NEXT:   call void @llvm.lifetime.start.p0(i64 4, ptr %[[byref_eff2]])
; CHECK-NEXT:   %[[m2:.+]] = load i32, ptr %malloccall1, align 4
; CHECK-NEXT:   %[[m2e:.+]] = icmp sle i32 %[[m2]], 0
; CHECK-NEXT:   br i1 %[[m2e]], label %[[exit2:__enzyme_mat_axpby_d__p0_p0_p0_p0_p0.exit[0-9]+]], label %[[work2:work.i[0-9]+]]
; CHECK: [[work2]]:
; CHECK-NEXT:   %[[sm2:.+]] = call { i32, i1 } @llvm.smul.with.overflow.i32(i32 %[[m2]], i32 %[[m2]])
; CHECK-NEXT:   %[[tot2:.+]] = extractvalue { i32, i1 } %[[sm2]], 0
; CHECK-NEXT:   %[[ovf2:.+]] = extractvalue { i32, i1 } %[[sm2]], 1
; CHECK-NEXT:   %[[fit2:.+]] = xor i1 %[[ovf2]], true
; CHECK-NEXT:   %[[ei2:eff.inner.i[0-9]+]] = select i1 %[[fit2]], i32 %[[tot2]], i32 %[[m2]]
; CHECK-NEXT:   %[[eo2:eff.outer.i[0-9]+]] = select i1 %[[fit2]], i32 1, i32 %[[m2]]
; CHECK-NEXT:   store i32 %[[ei2]], ptr %[[byref_eff2]], align 4
; CHECK-NEXT:   store i32 1, ptr %[[byref_one2]], align 4
; CHECK-NEXT:   %[[b2:.+]] = load double, ptr %malloccall2, align 8
; CHECK-NEXT:   %[[bz2:.+]] = fcmp oeq double %[[b2]], 0.000000e+00
; CHECK-NEXT:   br i1 %[[bz2]], label %[[bzero2:beta.zero.i[0-9]+]], label %[[bnz2:beta.nonzero.i[0-9]+]]
; CHECK: [[bzero2]]:
; CHECK-NEXT:   %[[zx2:.+]] = zext i32 %[[ei2]] to i64
; CHECK-NEXT:   %[[rb2:.+]] = mul i64 %[[zx2]], 8
; CHECK-NEXT:   br label %[[zloop2:zero.i[0-9]+]]
; CHECK: [[bnz2]]:
; CHECK-NEXT:   %[[bo2:.+]] = fcmp oeq double %[[b2]], 1.000000e+00
; CHECK-NEXT:   br i1 %[[bo2]], label %[[exit2]], label %[[bgen2:beta.gen.i[0-9]+]]
; CHECK: [[bgen2]]:
; CHECK-NEXT:   br label %[[sloop2:loop.i[0-9]+]]
; CHECK: [[zloop2]]:
; CHECK-NEXT:   %[[zj2:zero.j.i[0-9]+]] = phi i32 [ 0, %[[bzero2]] ], [ %[[zn2:zero.next.i[0-9]+]], %[[zloop2]] ]
; CHECK-NEXT:   %[[zms2:.+]] = sext i32 %[[m2]] to i64
; CHECK-NEXT:   %[[zjs2:.+]] = sext i32 %[[zj2]] to i64
; CHECK-NEXT:   %[[zo2:.+]] = mul i64 %[[zjs2]], %[[zms2]]
; CHECK-NEXT:   %[[zp2:.+]] = getelementptr double, ptr %"calloc'mi", i64 %[[zo2]]
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %[[zp2]], i8 0, i64 %[[rb2]], i1 false)
; CHECK-NEXT:   %[[zn2]] = add nuw nsw i32 %[[zj2]], 1
; CHECK-NEXT:   %[[zd2:.+]] = icmp eq i32 %[[zn2]], %[[eo2]]
; CHECK-NEXT:   br i1 %[[zd2]], label %[[exit2]], label %[[zloop2]]
; CHECK: [[sloop2]]:
; CHECK-NEXT:   %[[lj2:loop.j.i[0-9]+]] = phi i32 [ 0, %[[bgen2]] ], [ %[[ln2:loop.next.i[0-9]+]], %[[sloop2]] ]
; CHECK-NEXT:   %[[lms2:.+]] = sext i32 %[[m2]] to i64
; CHECK-NEXT:   %[[ljs2:.+]] = sext i32 %[[lj2]] to i64
; CHECK-NEXT:   %[[lo2:.+]] = mul i64 %[[ljs2]], %[[lms2]]
; CHECK-NEXT:   %[[lp2:.+]] = getelementptr double, ptr %"calloc'mi", i64 %[[lo2]]
; CHECK-NEXT:   call void @dscal_(ptr %[[byref_eff2]], ptr %malloccall2, ptr %[[lp2]], ptr %[[byref_one2]])
; CHECK-NEXT:   %[[ln2]] = add nuw nsw i32 %[[lj2]], 1
; CHECK-NEXT:   %[[ld2:.+]] = icmp eq i32 %[[ln2]], %[[eo2]]
; CHECK-NEXT:   br i1 %[[ld2]], label %[[exit2]], label %[[sloop2]]
; CHECK: [[exit2]]:
; CHECK-NEXT:   call void @llvm.lifetime.end.p0(i64 4, ptr %[[byref_one2]])
; CHECK-NEXT:   call void @llvm.lifetime.end.p0(i64 4, ptr %[[byref_eff2]])
; CHECK-NEXT:   call void @free(ptr nonnull %"calloc'mi")
; CHECK-NEXT:   call void @free(ptr %calloc)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
