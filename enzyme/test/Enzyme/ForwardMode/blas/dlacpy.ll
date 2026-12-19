; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -S -enzyme-detect-readthrow=0 | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S -enzyme-detect-readthrow=0 | FileCheck %s

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare dso_local void @__enzyme_fwddiff(...)

declare void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64)

define void @f(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb) {
entry:
  call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
  ret void
}

define void @active(i8* %uplo, i64* %m, i64* %n, double* %a, double* %da, i64* %lda, double* %b, double* %db, i64* %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*, i64*, i64*, double*, i64*, double*, i64*)* @f, metadata !"enzyme_const", i8* %uplo, metadata !"enzyme_const",  i64* %m,  metadata !"enzyme_const", i64* %n,  metadata !"enzyme_dup", double* %a, double* %da, metadata !"enzyme_const",  i64* %lda, metadata !"enzyme_dup",  double* %b, double* %db, metadata !"enzyme_const",  i64* %ldb)
  ret void
}

; CHECK: define internal void @fwddiffef(i8* %uplo, i64* %m, i64* %n, double* %a, double* %"a'", i64* %lda, double* %b, double* %"b'", i64* %ldb)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 8
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %"a'", i64* %lda, double* %"b'", i64* %ldb, i64 1)
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

define void @activeA(i8* %uplo, i64* %m, i64* %n, double* %a, double* %da, i64* %lda, double* %b, double* %db, i64* %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*, i64*, i64*, double*, i64*, double*, i64*)* @f, metadata !"enzyme_const", i8* %uplo, metadata !"enzyme_const",  i64* %m,  metadata !"enzyme_const", i64* %n,  metadata !"enzyme_dup", double* %a, double* %da, metadata !"enzyme_const",  i64* %lda, metadata !"enzyme_const",  double* %b,  metadata !"enzyme_const",  i64* %ldb)
  ret void
}


define void @activeB(i8* %uplo, i64* %m, i64* %n, double* %a, double* %da, i64* %lda, double* %b, double* %db, i64* %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*, i64*, i64*, double*, i64*, double*, i64*)* @f, metadata !"enzyme_const", i8* %uplo, metadata !"enzyme_const",  i64* %m,  metadata !"enzyme_const", i64* %n,  metadata !"enzyme_const", double* %a, metadata !"enzyme_const",  i64* %lda, metadata !"enzyme_dup",  double* %b, double* %db, metadata !"enzyme_const",  i64* %ldb)
  ret void
}

; CHECK: define internal void @fwddiffef.1(i8* %uplo, i64* %m, i64* %n, double* %a, double* %"a'", i64* %lda, double* %b, i64* %ldb)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 8
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

; CHECK: define internal void @fwddiffef.2(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, double* %"b'", i64* %ldb)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 8
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT:   %[[m:.+]] = load i64, i64* %m, align 8
; CHECK-NEXT:   %[[n:.+]] = load i64, i64* %n, align 8
; CHECK-NEXT:   %[[m0:.+]] = icmp sle i64 %[[m]], 0
; CHECK-NEXT:   %[[n0:.+]] = icmp sle i64 %[[n]], 0
; CHECK-NEXT:   %[[empty:.+]] = or i1 %[[m0]], %[[n0]]
; CHECK-NEXT:   br i1 %[[empty]], label %__enzyme_mat_zero_d_64__p0_p0_p0_p0_p0.exit, label %work.i
; CHECK: work.i:
; CHECK-NEXT:   %[[uv:.+]] = load i8, i8* %uplo, align 1
; CHECK-NEXT:   %[[isl:.+]] = icmp eq i8 %[[uv]], 108
; CHECK-NEXT:   %[[isL:.+]] = icmp eq i8 %[[uv]], 76
; CHECK-NEXT:   %[[lo:.+]] = or i1 %[[isL]], %[[isl]]
; CHECK-NEXT:   %[[isu:.+]] = icmp eq i8 %[[uv]], 117
; CHECK-NEXT:   %[[isU:.+]] = icmp eq i8 %[[uv]], 85
; CHECK-NEXT:   %[[up:.+]] = or i1 %[[isU]], %[[isu]]
; CHECK-NEXT:   %[[ldb:.+]] = load i64, i64* %ldb, align 8
; CHECK-NEXT:   %[[smul:.+]] = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %[[m]], i64 %[[n]])
; CHECK-NEXT:   %[[tot:.+]] = extractvalue { i64, i1 } %[[smul]], 0
; CHECK-NEXT:   %[[ovf:.+]] = extractvalue { i64, i1 } %[[smul]], 1
; CHECK-NEXT:   %[[fits:.+]] = xor i1 %[[ovf]], true
; CHECK-NEXT:   %[[tri:.+]] = or i1 %[[lo]], %[[up]]
; CHECK-NEXT:   %[[full:.+]] = xor i1 %[[tri]], true
; CHECK-NEXT:   %[[eqm:.+]] = icmp eq i64 %[[ldb]], %[[m]]
; CHECK-NEXT:   %[[c0:.+]] = and i1 %[[fits]], %[[eqm]]
; CHECK-NEXT:   %[[fc:.+]] = and i1 %[[full]], %[[c0]]
; CHECK-NEXT:   %eff.inner.i = select i1 %[[fc]], i64 %[[tot]], i64 %[[m]]
; CHECK-NEXT:   %eff.outer.i = select i1 %[[fc]], i64 1, i64 %[[n]]
; CHECK-NEXT:   %[[lt:.+]] = icmp slt i64 %[[n]], %[[m]]
; CHECK-NEXT:   %[[md:.+]] = select i1 %[[lt]], i64 %[[n]], i64 %[[m]]
; CHECK-NEXT:   %loop.outer.i = select i1 %[[lo]], i64 %[[md]], i64 %eff.outer.i
; CHECK-NEXT:   br label %zero.i
; CHECK: zero.i:
; CHECK-NEXT:   %zero.j.i = phi i64 [ 0, %work.i ], [ %zero.next.i, %zero.i ]
; CHECK-NEXT:   %[[jp1:.+]] = add i64 %zero.j.i, 1
; CHECK-NEXT:   %[[jlt:.+]] = icmp slt i64 %[[jp1]], %[[m]]
; CHECK-NEXT:   %[[end:.+]] = select i1 %[[jlt]], i64 %[[jp1]], i64 %[[m]]
; CHECK-NEXT:   %shift.i = select i1 %[[lo]], i64 %zero.j.i, i64 0
; CHECK-NEXT:   %[[el:.+]] = select i1 %[[up]], i64 %[[end]], i64 %eff.inner.i
; CHECK-NEXT:   %[[rem:.+]] = sub i64 %[[m]], %zero.j.i
; CHECK-NEXT:   %len.i = select i1 %[[lo]], i64 %[[rem]], i64 %[[el]]
; CHECK-NEXT:   %[[off0:.+]] = mul i64 %zero.j.i, %[[ldb]]
; CHECK-NEXT:   %[[off:.+]] = add i64 %shift.i, %[[off0]]
; CHECK-NEXT:   %[[gep:.+]] = getelementptr double, double* %"b'", i64 %[[off]]
; CHECK-NEXT:   %[[bytes:.+]] = mul i64 %len.i, 8
; CHECK-NEXT:   %[[dst:.+]] = bitcast double* %[[gep]] to i8*
; CHECK-NEXT:   call void @llvm.memset.p0i8.i64(i8* %[[dst]], i8 0, i64 %[[bytes]], i1 false)
; CHECK-NEXT:   %zero.next.i = add nuw nsw i64 %zero.j.i, 1
; CHECK-NEXT:   %[[done:.+]] = icmp eq i64 %zero.next.i, %loop.outer.i
; CHECK-NEXT:   br i1 %[[done]], label %zero.end.i, label %zero.i
; CHECK: zero.end.i:
; CHECK-NEXT:   br label %__enzyme_mat_zero_d_64__p0_p0_p0_p0_p0.exit
; CHECK: __enzyme_mat_zero_d_64__p0_p0_p0_p0_p0.exit:
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
