;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-lapack-copy=1 -S -enzyme-detect-readthrow=0 | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-lapack-copy=1 -S -enzyme-detect-readthrow=0 | FileCheck %s

declare void @dspmv_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i64) 

; 	character  	UPLO,
;		integer  	N,
;		real  	ALPHA,
;		real, dimension(*)  	AP,
;		real, dimension(*)  	X,
;		integer  	INCX,
;		real  	BETA,
;		real, dimension(*)  	Y,
;		integer  	INCY
;
define void @f(i8* noalias %AP, i8* noalias %X, i8* noalias %Y, i8* noalias %alpha, i8* noalias %beta) {
entry:
  %uplo = alloca i8, align 1
  %n = alloca i64, align 16
  %n_p = bitcast i64* %n to i8*
  %incx = alloca i64, align 16
  %incx_p = bitcast i64* %incx to i8*
  %incy = alloca i64, align 16
  %incy_p = bitcast i64* %incy to i8*
  ; 85 = U
  store i8 85, i8* %uplo, align 1
  store i64 4, i64* %n, align 16
  store i64 2, i64* %incx, align 16
  store i64 1, i64* %incy, align 16
  call void @dspmv_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %AP, i8* %X, i8* %incx_p, i8* %beta, i8* %Y, i8* %incy_p, i64 1) 
  %ptr = bitcast i8* %AP to double*
  store double 0.0000000e+00, double* %ptr, align 8
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %AP, i8* %dAP, i8* %X, i8* %dX, i8* %Y, i8* %dY, i8* %alpha, i8* %dalpha, i8* %beta, i8* %dbeta) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %AP, i8* %dAP, metadata !"enzyme_dup", i8* %X, i8* %dX, metadata !"enzyme_dup", i8* %Y, i8* %dY, metadata !"enzyme_dup", i8* %alpha, i8* %dalpha, metadata !"enzyme_dup", i8* %beta, i8* %dbeta)
  ret void
}


; CHECK: define internal void @diffef(i8* noalias %AP, i8* %"AP'", i8* noalias %X, i8* %"X'", i8* noalias %Y, i8* %"Y'", i8* noalias %alpha, i8* %"alpha'", i8* noalias %beta, i8* %"beta'"
; CHECK-NEXT: entry:
; CHECK-DAG:   %byref.abs.inc.i = alloca i64
; CHECK-DAG:   %byref. = alloca i64
; CHECK-DAG:   %ret = alloca double
; CHECK-DAG:   %byref.int.one = alloca i64
; CHECK-DAG:   %byref.constant.fp.1.0 = alloca double
; CHECK-DAG:   %byref.constant.fp.0.0 = alloca double
; CHECK-DAG:   %byref.constant.int.1 = alloca i64
; CHECK-DAG:   %byref.constant.int.16 = alloca i64
; CHECK-DAG:   %[[fp107:.+]] = alloca double
; CHECK:   %uplo = alloca i8, align 1
; CHECK-NEXT:   %n = alloca i64, align 16
; CHECK-NEXT:   %n_p = bitcast i64* %n to i8*
; CHECK-NEXT:   %incx = alloca i64, align 16
; CHECK-NEXT:   %incx_p = bitcast i64* %incx to i8*
; CHECK-NEXT:   %incy = alloca i64, align 16
; CHECK-NEXT:   %incy_p = bitcast i64* %incy to i8*
; CHECK-NEXT:   store i8 85, i8* %uplo, align 1
; CHECK-NEXT:   store i64 4, i64* %n, align 16
; CHECK-NEXT:   store i64 2, i64* %incx, align 16
; CHECK-NEXT:   store i64 1, i64* %incy, align 16
; CHECK-NEXT:   %[[nptr:.+]] = bitcast i8* %n_p to i64*
; CHECK-NEXT:   %[[nval:.+]] = load i64, i64* %[[nptr]]
; CHECK-NEXT:   %[[le0:.+]] = icmp sle i64 %[[nval]], 0
; CHECK-NEXT:   %[[npos:.+]] = select i1 %[[le0]], i64 0, i64 %[[nval]]
; CHECK-NEXT:   %[[np1:.+]] = add i64 %[[npos]], 1
; CHECK-NEXT:   %[[prod:.+]] = mul i64 %[[npos]], %[[np1]]
; CHECK-NEXT:   %[[aplen:.+]] = lshr i64 %[[prod]], 1
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %[[aplen]], 8
; CHECK-NEXT:   %malloccall = tail call noalias nonnull i8* @malloc(i64 %mallocsize)
; CHECK-NEXT:   %cache.ap = bitcast i8* %malloccall to double*
; CHECK-NEXT:   %[[apbytes:.+]] = mul i64 %[[aplen]], 8
; CHECK-NEXT:   call void @llvm.memcpy.p0f64.p0i8.i64(double* %cache.ap, i8* %AP, i64 %[[apbytes]], i1 false)
; CHECK-NEXT:   %[[nptr2:.+]] = bitcast i8* %n_p to i64*
; CHECK-NEXT:   %[[nval2:.+]] = load i64, i64* %[[nptr2]]
; CHECK-NEXT:   %mallocsize1 = mul nuw nsw i64 %[[nval2]], 8
; CHECK-NEXT:   %malloccall2 = tail call noalias nonnull i8* @malloc(i64 %mallocsize1)
; CHECK-NEXT:   %cache.y = bitcast i8* %malloccall2 to double*
; CHECK-NEXT:   store i64 1, i64* %byref.
; CHECK-NEXT:   call void @dcopy_64_(i8* %n_p, i8* %Y, i8* %incy_p, double* %cache.y, i64* %byref.)
; CHECK-NEXT:   call void @dspmv_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %AP, i8* %X, i8* %incx_p, i8* %beta, i8* %Y, i8* %incy_p, i64 1)
; CHECK-NEXT:   %"ptr'ipc" = bitcast i8* %"AP'" to double*
; CHECK-NEXT:   %ptr = bitcast i8* %AP to double*
; CHECK-NEXT:   store double 0.000000e+00, double* %ptr, align 8, !alias.scope ![[scope:[0-9]+]], !noalias ![[noalias:[0-9]+]]
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:                                      ; preds = %entry
; CHECK-NEXT:   store double 0.000000e+00, double* %"ptr'ipc", align 8, !alias.scope ![[noalias]], !noalias ![[scope]]
; CHECK-NEXT:   %[[i10:.+]] = bitcast double* %cache.ap to i8*
; CHECK-NEXT:   %[[i11:.+]] = bitcast double* %cache.y to i8*
; CHECK-NEXT:   %[[i12:.+]] = bitcast double* %cache.y to i8*
; CHECK-NEXT:   store i64 1, i64* %byref.int.one

; CHECK-NEXT:   %[[i6:.+]] = bitcast i8* %n_p to i64*
; CHECK-NEXT:   %[[i7:.+]] = load i64, i64* %[[i6]]
; CHECK-NEXT:   %mallocsize4 = mul nuw nsw i64 %[[i7]], 8
; CHECK-NEXT:   %malloccall5 = tail call noalias nonnull i8* @malloc(i64 %mallocsize4)
; CHECK-NEXT:   %[[mat_y0:.+]] = bitcast i8* %malloccall5 to double*
; CHECK-NEXT:   %[[i9:.+]] = bitcast double* %[[mat_y0]] to i8*

; CHECK-NEXT:   store double 1.000000e+00, double* %byref.constant.fp.1.0
; CHECK-NEXT:   %fpcast.constant.fp.1.0 = bitcast double* %byref.constant.fp.1.0 to i8*
; CHECK-NEXT:   store double 0.000000e+00, double* %byref.constant.fp.0.0
; CHECK-NEXT:   %fpcast.constant.fp.0.0 = bitcast double* %byref.constant.fp.0.0 to i8*
; CHECK-NEXT:   store i64 1, i64* %byref.constant.int.1
; CHECK-NEXT:   call void bitcast (void (i8*, i8*, i8*, i8*, i8*, i8*, i8*, i8*, i8*, i64)* @dspmv_64_ to void (i8*, i8*, i8*, i8*, i8*, i8*, i8*, i8*, i64*, i64)*)(i8* %uplo, i8* %n_p, i8* %fpcast.constant.fp.1.0, i8* %[[i10]], i8* %X, i8* %incx_p, i8* %fpcast.constant.fp.0.0, i8* %[[i9]], i64* %byref.constant.int.1, i64 1)
; CHECK-NEXT:   store i64 1, i64* %byref.constant.int.16
; CHECK-NEXT:   %[[i13:.+]] = call fast double @ddot_64_(i8* %n_p, i8* %"Y'", i8* %incy_p, i8* %[[i9]], i64* %byref.constant.int.16)
; CHECK-NEXT:   %[[i14:.+]] = bitcast i8* %"alpha'" to double*
; CHECK-NEXT:   %[[i15:.+]] = load double, double* %[[i14]]
; CHECK-NEXT:   %[[i16:.+]] = fadd fast double %[[i15]], %[[i13]]
; CHECK-NEXT:   store double %[[i16]], double* %[[i14]]
; CHECK-NEXT:   %[[forfree:.+]] = bitcast double* %[[mat_y0]] to i8* 
; CHECK-NEXT:   tail call void @free(i8* nonnull %[[forfree]])
; CHECK-NEXT:   call void @dspr2_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %X, i8* %incx_p, i8* %"Y'", i8* %incy_p, i8* %"AP'", i64 1)
; CHECK:   %[[dn:.+]] = load i64, i64* %n
; CHECK-NEXT:   %[[dle0:.+]] = icmp sle i64 %[[dn]], 0
; CHECK-NEXT:   br i1 %[[dle0]], label %__enzyme_spmv_diag_d_64__p0_p0_p0_p0_p0_p0_p0_p0.exit, label %work.i

; CHECK: work.i:                                           ; preds = %invertentry
; CHECK-NEXT:   %loaded.trans.i = load i8, i8* %uplo
; CHECK-DAG:   %[[iu0:.+]] = icmp eq i8 %loaded.trans.i, 76
; CHECK-DAG:   %[[iu1:.+]] = icmp eq i8 %loaded.trans.i, 108
; CHECK-NEXT:   %[[isl:.+]] = or i1 %[[iu1]], %[[iu0]]
; CHECK-NEXT:   %[[aptr:.+]] = bitcast i8* %alpha to double*
; CHECK-NEXT:   %[[aval:.+]] = load double, double* %[[aptr]]
; CHECK-NEXT:   %[[ix:.+]] = load i64, i64* %incx
; CHECK-NEXT:   %[[iy:.+]] = load i64, i64* %incy
; CHECK:   %[[xcast:.+]] = bitcast i8* %X to double*
; CHECK-NEXT:   %[[ycast:.+]] = bitcast i8* %"Y'" to double*
; CHECK-NEXT:   %[[apcast:.+]] = bitcast i8* %"AP'" to double*
; CHECK-NEXT:   br label %loop.i

; CHECK: loop.i:                                           ; preds = %loop.i, %work.i
; CHECK-NEXT:   %i.i = phi i64 [ 0, %work.i ], [ %i.next.i, %loop.i ]
; CHECK-NEXT:   %k.i = phi i64 [ 0, %work.i ], [ %k.next.i, %loop.i ]
; CHECK:   %x.val.i = load double, double*
; CHECK:   %y.val.i = load double, double*
; CHECK:   %k.ptr.i = getelementptr inbounds double, double* %[[apcast]], i64 %k.i
; CHECK-NEXT:   %k.val.i = load double, double* %k.ptr.i
; CHECK-NEXT:   %[[knew:.+]] = fsub fast double %k.val.i,
; CHECK-NEXT:   store double %[[knew]], double* %k.ptr.i
; CHECK-NEXT:   %[[nmi:.+]] = sub i64 %[[dn]], %i.i
; CHECK-NEXT:   %[[ip2:.+]] = add i64 %i.i, 2
; CHECK-NEXT:   %k.step.i = select i1 %[[isl]], i64 %[[nmi]], i64 %[[ip2]]
; CHECK-NEXT:   %i.next.i = add i64 %i.i, 1
; CHECK-NEXT:   %k.next.i = add i64 %k.i, %k.step.i
; CHECK-NEXT:   %[[done:.+]] = icmp eq i64 %i.next.i, %[[dn]]
; CHECK-NEXT:   br i1 %[[done]], label %__enzyme_spmv_diag_d_64__p0_p0_p0_p0_p0_p0_p0_p0.exit, label %loop.i

; CHECK: __enzyme_spmv_diag_d_64__p0_p0_p0_p0_p0_p0_p0_p0.exit: ; preds = %invertentry, %loop.i
; CHECK-NEXT:   store double 1.000000e+00, double* %[[fp107]]
; CHECK-NEXT:   %[[fp108:.+]] = bitcast double* %[[fp107]] to i8*
; CHECK-NEXT:   call void @dspmv_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %[[i10]], i8* %"Y'", i8* %incy_p, i8* %[[fp108]], i8* %"X'", i8* %incx_p, i64 1)
; CHECK-NEXT:   %[[i32:.+]] = call fast double @ddot_64_(i8* %n_p, i8* %"Y'", i8* %incy_p, i8* %[[i11]], i64* %byref.int.one)
; CHECK-NEXT:   %[[i33:.+]] = bitcast i8* %"beta'" to double*
; CHECK-NEXT:   %[[i34:.+]] = load double, double* %[[i33]]
; CHECK-NEXT:   %[[i35:.+]] = fadd fast double %[[i34]], %[[i32]]
; CHECK-NEXT:   store double %[[i35]], double* %[[i33]]
; CHECK:   call void @dscal_64_(i8* %n_p, i8* %beta, i8* %"Y'", i8* %{{.+}})
; CHECK:   %[[i36:.+]] = bitcast double* %cache.ap to i8*
; CHECK-NEXT:   tail call void @free(i8* nonnull %[[i36]])
; CHECK-NEXT:   %[[i37:.+]] = bitcast double* %cache.y to i8*
; CHECK-NEXT:   tail call void @free(i8* nonnull %[[i37]])
; CHECK-NEXT:   ret void
; CHECK: }
