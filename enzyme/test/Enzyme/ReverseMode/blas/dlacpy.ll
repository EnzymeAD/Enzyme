; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -S -enzyme-detect-readthrow=0 | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S -enzyme-detect-readthrow=0 | FileCheck %s

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare dso_local void @__enzyme_autodiff(...)

declare void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64)

define void @f(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb) {
entry:
  call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
  ret void
}

define void @active(i8* %uplo, i64* %m, i64* %n, double* %a, double* %da, i64* %lda, double* %b, double* %db, i64* %ldb) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i64*, i64*, double*, i64*, double*, i64*)* @f, metadata !"enzyme_const", i8* %uplo, metadata !"enzyme_const",  i64* %m,  metadata !"enzyme_const", i64* %n,  metadata !"enzyme_dup", double* %a, double* %da, metadata !"enzyme_const",  i64* %lda, metadata !"enzyme_dup",  double* %b, double* %db, metadata !"enzyme_const",  i64* %ldb)
  ret void
}

; CHECK: define internal void @diffef(i8* %uplo, i64* %m, i64* %n, double* %a, double* %"a'", i64* %lda, double* %b, double* %"b'", i64* %ldb)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %ret = alloca double, align 8
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:                                      ; preds = %entry
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 8
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata ![[SA:[0-9]+]])
; CHECK-NEXT:   call void @llvm.experimental.noalias.scope.decl(metadata ![[SB:[0-9]+]])
; CHECK-NEXT:   %[[lm:.+]] = load i64, i64* %m, align 8, !noalias ![[SAB:[0-9]+]]
; CHECK-NEXT:   %[[ln:.+]] = load i64, i64* %n, align 8, !noalias ![[SAB]]
; CHECK-NEXT:   %[[lm0:.+]] = icmp sle i64 %[[lm]], 0
; CHECK-NEXT:   %[[ln0:.+]] = icmp sle i64 %[[ln]], 0
; CHECK-NEXT:   %[[lempty:.+]] = or i1 %[[lm0]], %[[ln0]]
; CHECK-NEXT:   br i1 %[[lempty]], label %__enzyme_lacpy_rev_d_64__p0_p0_p0_p0_p0_p0_p0.exit, label %work.i

; CHECK: work.i:                                           ; preds = %invertentry
; CHECK-NEXT:   %[[luv:.+]] = load i8, i8* %uplo, align 1, !noalias ![[SAB]]
; CHECK-NEXT:   %[[lisL:.+]] = icmp eq i8 %[[luv]], 76
; CHECK-NEXT:   %[[lisl:.+]] = icmp eq i8 %[[luv]], 108
; CHECK-NEXT:   %[[llo:.+]] = or i1 %[[lisL]], %[[lisl]]
; CHECK-NEXT:   %[[lisU:.+]] = icmp eq i8 %[[luv]], 85
; CHECK-NEXT:   %[[lisu:.+]] = icmp eq i8 %[[luv]], 117
; CHECK-NEXT:   %[[lup:.+]] = or i1 %[[lisU]], %[[lisu]]
; CHECK-NEXT:   %[[llda:.+]] = load i64, i64* %lda, align 8, !noalias ![[SAB]]
; CHECK-NEXT:   %[[lldb:.+]] = load i64, i64* %ldb, align 8, !noalias ![[SAB]]
; CHECK-NEXT:   %[[lsmul:.+]] = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %[[lm]], i64 %[[ln]])
; CHECK-NEXT:   %[[ltot:.+]] = extractvalue { i64, i1 } %[[lsmul]], 0
; CHECK-NEXT:   %[[lovf:.+]] = extractvalue { i64, i1 } %[[lsmul]], 1
; CHECK-NEXT:   %[[lfits:.+]] = xor i1 %[[lovf]], true
; CHECK-NEXT:   %[[ltri:.+]] = or i1 %[[llo]], %[[lup]]
; CHECK-NEXT:   %[[lfull:.+]] = xor i1 %[[ltri]], true
; CHECK-NEXT:   %[[lca:.+]] = icmp eq i64 %[[llda]], %[[lm]]
; CHECK-NEXT:   %[[lcb:.+]] = icmp eq i64 %[[lldb]], %[[lm]]
; CHECK-NEXT:   %[[lcab:.+]] = and i1 %[[lca]], %[[lcb]]
; CHECK-NEXT:   %[[lfc0:.+]] = and i1 %[[lfits]], %[[lcab]]
; CHECK-NEXT:   %[[lfc:.+]] = and i1 %[[lfull]], %[[lfc0]]
; CHECK-NEXT:   %eff.inner.i = select i1 %[[lfc]], i64 %[[ltot]], i64 %[[lm]]
; CHECK-NEXT:   %eff.outer.i = select i1 %[[lfc]], i64 1, i64 %[[ln]]
; CHECK-NEXT:   %[[llt:.+]] = icmp slt i64 %[[ln]], %[[lm]]
; CHECK-NEXT:   %[[lmd:.+]] = select i1 %[[llt]], i64 %[[ln]], i64 %[[lm]]
; CHECK-NEXT:   %loop.outer.i = select i1 %[[llo]], i64 %[[lmd]], i64 %eff.outer.i
; CHECK-NEXT:   br label %lacpy.rev.j.hdr.i

; CHECK: lacpy.rev.j.hdr.i:                                ; preds = %lacpy.rev.i.end.i, %work.i
; CHECK-NEXT:   %lacpy.rev.j.i.i = phi i64 [ 0, %work.i ], [ %lacpy.rev.j.next.i, %lacpy.rev.i.end.i ]
; CHECK-NEXT:   %[[ljcmp:.+]] = icmp slt i64 %lacpy.rev.j.i.i, %loop.outer.i
; CHECK-NEXT:   br i1 %[[ljcmp]], label %lacpy.rev.j.body.i, label %lacpy.rev.j.end.i

; CHECK: lacpy.rev.j.body.i:                               ; preds = %lacpy.rev.j.hdr.i
; CHECK-NEXT:   %[[ljp1:.+]] = add i64 %lacpy.rev.j.i.i, 1
; CHECK-NEXT:   %[[ljlt:.+]] = icmp slt i64 %[[ljp1]], %[[lm]]
; CHECK-NEXT:   %[[lend:.+]] = select i1 %[[ljlt]], i64 %[[ljp1]], i64 %[[lm]]
; CHECK-NEXT:   %shift.i = select i1 %[[llo]], i64 %lacpy.rev.j.i.i, i64 0
; CHECK-NEXT:   %[[lrem:.+]] = sub i64 %[[lm]], %lacpy.rev.j.i.i
; CHECK-NEXT:   %[[lel:.+]] = select i1 %[[lup]], i64 %[[lend]], i64 %eff.inner.i
; CHECK-NEXT:   %len.i = select i1 %[[llo]], i64 %[[lrem]], i64 %[[lel]]
; CHECK-NEXT:   %[[la0:.+]] = mul i64 %lacpy.rev.j.i.i, %[[llda]]
; CHECK-NEXT:   %[[laoff:.+]] = add i64 %shift.i, %[[la0]]
; CHECK-NEXT:   %[[lb0:.+]] = mul i64 %lacpy.rev.j.i.i, %[[lldb]]
; CHECK-NEXT:   %[[lboff:.+]] = add i64 %shift.i, %[[lb0]]
; CHECK-NEXT:   %[[ldaj:.+]] = getelementptr inbounds double, double* %"a'", i64 %[[laoff]]
; CHECK-NEXT:   %[[ldbj:.+]] = getelementptr inbounds double, double* %"b'", i64 %[[lboff]]
; CHECK-NEXT:   br label %lacpy.rev.i.i

; CHECK: lacpy.rev.j.end.i:                                ; preds = %lacpy.rev.j.hdr.i
; CHECK-NEXT:   br label %__enzyme_lacpy_rev_d_64__p0_p0_p0_p0_p0_p0_p0.exit

; CHECK: lacpy.rev.i.i:                                    ; preds = %lacpy.rev.i.i, %lacpy.rev.j.body.i
; CHECK-NEXT:   %lacpy.rev.i.j.i = phi i64 [ 0, %lacpy.rev.j.body.i ], [ %lacpy.rev.i.next.i, %lacpy.rev.i.i ]
; CHECK-NEXT:   %[[ldae:.+]] = getelementptr inbounds double, double* %[[ldaj]], i64 %lacpy.rev.i.j.i
; CHECK-NEXT:   %[[ldbe:.+]] = getelementptr inbounds double, double* %[[ldbj]], i64 %lacpy.rev.i.j.i
; CHECK-NEXT:   %[[lbv:.+]] = load double, double* %[[ldbe]], align 8, !alias.scope ![[SB]], !noalias ![[SA]]
; CHECK-NEXT:   %[[lav:.+]] = load double, double* %[[ldae]], align 8, !alias.scope ![[SA]], !noalias ![[SB]]
; CHECK-NEXT:   %[[lsum:.+]] = fadd double %[[lav]], %[[lbv]]
; CHECK-NEXT:   store double %[[lsum]], double* %[[ldae]], align 8, !alias.scope ![[SA]], !noalias ![[SB]]
; CHECK-NEXT:   store double 0.000000e+00, double* %[[ldbe]], align 8, !alias.scope ![[SB]], !noalias ![[SA]]
; CHECK-NEXT:   %lacpy.rev.i.next.i = add nuw nsw i64 %lacpy.rev.i.j.i, 1
; CHECK-NEXT:   %[[lidone:.+]] = icmp eq i64 %lacpy.rev.i.next.i, %len.i
; CHECK-NEXT:   br i1 %[[lidone]], label %lacpy.rev.i.end.i, label %lacpy.rev.i.i

; CHECK: lacpy.rev.i.end.i:                                ; preds = %lacpy.rev.i.i
; CHECK-NEXT:   %lacpy.rev.j.next.i = add i64 %lacpy.rev.j.i.i, 1
; CHECK-NEXT:   br label %lacpy.rev.j.hdr.i

; CHECK: __enzyme_lacpy_rev_d_64__p0_p0_p0_p0_p0_p0_p0.exit: ; preds = %invertentry, %lacpy.rev.j.end.i
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
; CHECK: ; Function Attrs: {{.*(argmemonly.*mustprogress nofree norecurse nosync nounwind willreturn|mustprogress nofree norecurse nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_lacpy_rev_d_64__p0_p0_p0_p0_p0_p0_p0(i8* nocapture readonly %{{[0-9]+}}, i64* nocapture readonly %{{[0-9]+}}, i64* nocapture readonly %{{[0-9]+}}, double* noalias nocapture %{{[0-9]+}}, i64* nocapture readonly %{{[0-9]+}}, double* noalias nocapture %{{[0-9]+}}, i64* nocapture readonly %{{[0-9]+}})

define void @activeA(i8* %uplo, i64* %m, i64* %n, double* %a, double* %da, i64* %lda, double* %b, double* %db, i64* %ldb) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i64*, i64*, double*, i64*, double*, i64*)* @f, metadata !"enzyme_const", i8* %uplo, metadata !"enzyme_const",  i64* %m,  metadata !"enzyme_const", i64* %n,  metadata !"enzyme_dup", double* %a, double* %da, metadata !"enzyme_const",  i64* %lda, metadata !"enzyme_const",  double* %b,  metadata !"enzyme_const",  i64* %ldb)
  ret void
}

; CHECK: define internal void @diffef.1(i8* %uplo, i64* %m, i64* %n, double* %a, double* %"a'", i64* %lda, double* %b, i64* %ldb)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %ret = alloca double, align 8
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:                                      ; preds = %entry
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 8
; CHECK-NEXT:   ret void
; CHECK-NEXT: }


define void @activeB(i8* %uplo, i64* %m, i64* %n, double* %a, double* %da, i64* %lda, double* %b, double* %db, i64* %ldb) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i64*, i64*, double*, i64*, double*, i64*)* @f, metadata !"enzyme_const", i8* %uplo, metadata !"enzyme_const",  i64* %m,  metadata !"enzyme_const", i64* %n,  metadata !"enzyme_const", double* %a, metadata !"enzyme_const",  i64* %lda, metadata !"enzyme_dup",  double* %b, double* %db, metadata !"enzyme_const",  i64* %ldb)
  ret void
}

; CHECK: define internal void @diffef.2(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, double* %"b'", i64* %ldb)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %ret = alloca double, align 8
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %m, i64* %n, double* %a, i64* %lda, double* %b, i64* %ldb, i64 1)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:                                      ; preds = %entry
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
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

