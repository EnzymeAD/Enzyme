; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The outlined function of an OpenMP parallel region has a loop in each of two
; mutually exclusive branches, each caching a double per iteration. The caller
; of the outlined function allocates both caches, whichever of the loops the
; threads run, so the two do not share a slot of its tape.

%struct.ident_t = type { i32, i32, i32, i32, ptr }

@0 = private unnamed_addr constant [23 x i8] c";unknown;unknown;0;0;;\00", align 1
@1 = private unnamed_addr constant %struct.ident_t { i32 0, i32 514, i32 0, i32 0, ptr @0 }, align 8
@2 = private unnamed_addr constant %struct.ident_t { i32 0, i32 2, i32 0, i32 0, ptr @0 }, align 8

declare void @__enzyme_autodiff(...)
declare void @__kmpc_for_static_init_8u(ptr, i32, i32, ptr, ptr, ptr, ptr, i64, i64)
declare void @__kmpc_for_static_fini(ptr, i32)
declare !callback !0 void @__kmpc_fork_call(ptr, i32, ptr, ...)

define void @caller(ptr %x, ptr %dx, i64 %length, i1 %c) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %length, i1 %c)
  ret void
}

define void @f(ptr %x, i64 %length, i1 %c) {
entry:
  %cext = zext i1 %c to i64
  tail call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr nonnull @2, i32 3, ptr @.omp_outlined., i64 %length, ptr %x, i64 %cext)
  ret void
}

define internal void @.omp_outlined.(ptr noalias nocapture readonly %.global_tid., ptr noalias nocapture readnone %.bound_tid., i64 %length, ptr nocapture nonnull align 8 dereferenceable(8) %tmp, i64 %cext) {
entry:
  %.omp.lb = alloca i64, align 8
  %.omp.ub = alloca i64, align 8
  %.omp.stride = alloca i64, align 8
  %.omp.is_last = alloca i32, align 4
  %c = icmp ne i64 %cext, 0
  %sub4 = add i64 %length, -1
  %cmp.not = icmp eq i64 %length, 0
  br i1 %cmp.not, label %omp.precond.end, label %omp.precond.then

omp.precond.then:
  store i64 0, ptr %.omp.lb, align 8
  store i64 %sub4, ptr %.omp.ub, align 8
  store i64 1, ptr %.omp.stride, align 8
  store i32 0, ptr %.omp.is_last, align 4
  %tid = load i32, ptr %.global_tid., align 4
  call void @__kmpc_for_static_init_8u(ptr nonnull @1, i32 %tid, i32 34, ptr nonnull %.omp.is_last, ptr nonnull %.omp.lb, ptr nonnull %.omp.ub, ptr nonnull %.omp.stride, i64 1, i64 1)
  %ub0 = load i64, ptr %.omp.ub, align 8
  %cmp6 = icmp ugt i64 %ub0, %sub4
  %cond = select i1 %cmp6, i64 %sub4, i64 %ub0
  store i64 %cond, ptr %.omp.ub, align 8
  %lb = load i64, ptr %.omp.lb, align 8
  %add29 = add i64 %cond, 1
  %cmp730 = icmp ult i64 %lb, %add29
  br i1 %cmp730, label %split, label %omp.loop.exit

split:
  br i1 %c, label %sq.body, label %cube.body

sq.body:
  %i = phi i64 [ %i.next, %sq.body ], [ %lb, %split ]
  %gi = getelementptr inbounds double, ptr %tmp, i64 %i
  %vi = load double, ptr %gi, align 8
  %si = fmul double %vi, %vi
  store double %si, ptr %gi, align 8
  %i.next = add nuw i64 %i, 1
  %ubi = load i64, ptr %.omp.ub, align 8
  %addi = add i64 %ubi, 1
  %cmpi = icmp ult i64 %i.next, %addi
  br i1 %cmpi, label %sq.body, label %omp.loop.exit

cube.body:
  %j = phi i64 [ %j.next, %cube.body ], [ %lb, %split ]
  %gj = getelementptr inbounds double, ptr %tmp, i64 %j
  %vj = load double, ptr %gj, align 8
  %sj = fmul double %vj, %vj
  %cj = fmul double %sj, %vj
  store double %cj, ptr %gj, align 8
  %j.next = add nuw i64 %j, 1
  %ubj = load i64, ptr %.omp.ub, align 8
  %addj = add i64 %ubj, 1
  %cmpj = icmp ult i64 %j.next, %addj
  br i1 %cmpj, label %cube.body, label %omp.loop.exit

omp.loop.exit:
  call void @__kmpc_for_static_fini(ptr nonnull @1, i32 %tid)
  br label %omp.precond.end

omp.precond.end:
  ret void
}

!0 = !{!1}
!1 = !{i64 2, i64 -1, i64 -1, i1 true}

; CHECK: define internal void @diffef(
; CHECK:   %[[T:.+]] = insertvalue { ptr, ptr } {{(undef|poison)}}, ptr %{{.+}}, 0
; CHECK:   insertvalue { ptr, ptr } %[[T]], ptr %{{.+}}, 1

; CHECK: define internal void @diffe.omp_outlined.(
; CHECK:   %truetape = load { ptr, ptr }, ptr %tapeArg
