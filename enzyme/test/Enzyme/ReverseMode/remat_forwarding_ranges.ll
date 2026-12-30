; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The allocation %a of each function below can be rematerialized in the reverse
; pass only if no store which may execute after one of its loads overwrites the
; bytes that load read. Where %a is rematerialized the tape holds just the
; stored value; otherwise the tape also holds a pointer to the cached %a.

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare void @__enzyme_autodiff(...)

define internal float @sink_f32(ptr nocapture readonly %a) noinline readonly {
entry:
  %v = load float, ptr %a, align 4
  ret float %v
}

define internal double @sink_f64(ptr nocapture readonly %a) noinline readonly {
entry:
  %v = load double, ptr %a, align 8
  ret double %v
}

; The memset of all of %a precedes every load, and each later store writes a
; slot no earlier load read: rematerialized.
; CHECK-DAG: define internal double @augmented_f_disjoint(
; CHECK-DAG: define internal void @diffef_disjoint({{.*}} double %vx)
define internal void @f_disjoint(ptr nocapture %x) noinline {
entry:
  %a = alloca [4 x double], align 8
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 32, i1 false)
  %vx = load double, ptr %x, align 8
  store double %vx, ptr %a, align 8
  %v0 = load double, ptr %a, align 8
  %p1 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 1
  %m = fmul double %v0, %v0
  store double %m, ptr %p1, align 8
  %v1 = load double, ptr %p1, align 8
  %sv = call double @sink_f64(ptr %a)
  %res = fadd double %v1, %sv
  store double %res, ptr %x, align 8
  ret void
}

; The store of bytes [0, 8) after the load of bytes [4, 8) overlaps it in part:
; not rematerialized.
; CHECK-DAG: define internal { ptr, float } @augmented_f_partial_overlap(
; CHECK-DAG: define internal void @diffef_partial_overlap({{.*}} { ptr, float } %tapeArg)
define internal void @f_partial_overlap(ptr nocapture %x) noinline {
entry:
  %a = alloca [4 x float], align 8
  %vx = load double, ptr %x, align 8
  %xf = fptrunc double %vx to float
  %vec0 = insertelement <2 x float> poison, float %xf, i32 0
  %vec1 = insertelement <2 x float> %vec0, float %xf, i32 1
  store <2 x float> %vec1, ptr %a, align 8
  %p4 = getelementptr inbounds i8, ptr %a, i64 4
  %v = load float, ptr %p4, align 4
  store <2 x float> %vec1, ptr %a, align 8
  %sv = call float @sink_f32(ptr %a)
  %fsum = fadd float %v, %sv
  %d = fpext float %fsum to double
  store double %d, ptr %x, align 8
  ret void
}

; The store of bytes [4, 8) after the load of bytes [0, 8) begins inside it:
; not rematerialized.
; CHECK-DAG: define internal { ptr, float } @augmented_f_store_inside_load(
; CHECK-DAG: define internal void @diffef_store_inside_load({{.*}} { ptr, float } %tapeArg)
define internal void @f_store_inside_load(ptr nocapture %x) noinline {
entry:
  %a = alloca [4 x float], align 8
  %vx = load double, ptr %x, align 8
  %xf = fptrunc double %vx to float
  %vec0 = insertelement <2 x float> poison, float %xf, i32 0
  %vec1 = insertelement <2 x float> %vec0, float %xf, i32 1
  store <2 x float> %vec1, ptr %a, align 8
  %v = load <2 x float>, ptr %a, align 8
  %p4 = getelementptr inbounds i8, ptr %a, i64 4
  store float %xf, ptr %p4, align 4
  %sv = call float @sink_f32(ptr %a)
  %e = extractelement <2 x float> %v, i32 0
  %fsum = fadd float %e, %sv
  %d = fpext float %fsum to double
  store double %d, ptr %x, align 8
  ret void
}

; The store of bytes [8, 12) after the load of bytes [4, 8) is adjacent to it
; but does not overlap it: rematerialized.
; CHECK-DAG: define internal float @augmented_f_adjacent(
; CHECK-DAG: define internal void @diffef_adjacent({{.*}} float %xf)
define internal void @f_adjacent(ptr nocapture %x) noinline {
entry:
  %a = alloca [4 x float], align 8
  %vx = load double, ptr %x, align 8
  %xf = fptrunc double %vx to float
  %vec0 = insertelement <2 x float> poison, float %xf, i32 0
  %vec1 = insertelement <2 x float> %vec0, float %xf, i32 1
  store <2 x float> %vec1, ptr %a, align 8
  %p4 = getelementptr inbounds i8, ptr %a, i64 4
  %v = load float, ptr %p4, align 4
  %p8 = getelementptr inbounds i8, ptr %a, i64 8
  store float %xf, ptr %p8, align 4
  %sv = call float @sink_f32(ptr %a)
  %fsum = fadd float %v, %sv
  %d = fpext float %fsum to double
  store double %d, ptr %x, align 8
  ret void
}

; The store at an offset which is not constant, after the load, may write any
; of %a: not rematerialized.
; CHECK-DAG: define internal { ptr, double } @augmented_f_unknown_offset(
; CHECK-DAG: define internal void @diffef_unknown_offset({{.*}} { ptr, double } %tapeArg)
define internal void @f_unknown_offset(ptr nocapture %x, i64 %i) noinline {
entry:
  %a = alloca [4 x double], align 8
  %vx = load double, ptr %x, align 8
  store double %vx, ptr %a, align 8
  %v0 = load double, ptr %a, align 8
  %m = fmul double %v0, %v0
  %pi = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 %i
  store double %m, ptr %pi, align 8
  %sv = call double @sink_f64(ptr %a)
  store double %sv, ptr %x, align 8
  ret void
}

; Of the stores to the four slots of %a, only the last one, to the first slot,
; follows the load of that slot: not rematerialized.
; CHECK-DAG: define internal { ptr, double } @augmented_f_overwrite_first(
; CHECK-DAG: define internal void @diffef_overwrite_first({{.*}} { ptr, double } %tapeArg)
define internal void @f_overwrite_first(ptr nocapture %x) noinline {
entry:
  %a = alloca [4 x double], align 8
  %p1 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 1
  %p2 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 2
  %p3 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 3
  %vx = load double, ptr %x, align 8
  store double %vx, ptr %a, align 8
  store double %vx, ptr %p1, align 8
  store double %vx, ptr %p2, align 8
  store double %vx, ptr %p3, align 8
  %v = load double, ptr %a, align 8
  %m = fmul double %v, %v
  store double %m, ptr %a, align 8
  %sv = call double @sink_f64(ptr %a)
  store double %sv, ptr %x, align 8
  ret void
}

; Likewise for the last slot.
; CHECK-DAG: define internal { ptr, double } @augmented_f_overwrite_last(
; CHECK-DAG: define internal void @diffef_overwrite_last({{.*}} { ptr, double } %tapeArg)
define internal void @f_overwrite_last(ptr nocapture %x) noinline {
entry:
  %a = alloca [4 x double], align 8
  %p1 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 1
  %p2 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 2
  %p3 = getelementptr inbounds [4 x double], ptr %a, i64 0, i64 3
  %vx = load double, ptr %x, align 8
  store double %vx, ptr %a, align 8
  store double %vx, ptr %p1, align 8
  store double %vx, ptr %p2, align 8
  store double %vx, ptr %p3, align 8
  %v = load double, ptr %p3, align 8
  %m = fmul double %v, %v
  store double %m, ptr %p3, align 8
  %sv = call double @sink_f64(ptr %a)
  store double %sv, ptr %x, align 8
  ret void
}

; The store in %right cannot execute after the load in %left: rematerialized.
; CHECK-DAG: define internal double @augmented_f_diamond_ok(
; CHECK-DAG: define internal void @diffef_diamond_ok({{.*}} double %vx)
define internal void @f_diamond_ok(ptr nocapture %x, i1 %c) noinline {
entry:
  %a = alloca [4 x double], align 8
  %vx = load double, ptr %x, align 8
  store double %vx, ptr %a, align 8
  br i1 %c, label %left, label %right
left:
  %v0 = load double, ptr %a, align 8
  %m = fmul double %v0, %v0
  store double %m, ptr %x, align 8
  br label %merge
right:
  store double 2.0, ptr %a, align 8
  br label %merge
merge:
  %sv = call double @sink_f64(ptr %a)
  store double %sv, ptr %x, align 8
  ret void
}

; The store in %merge may execute after the load in %left: not rematerialized.
; CHECK-DAG: define internal { ptr, double } @augmented_f_diamond_overwrite(
; CHECK-DAG: define internal void @diffef_diamond_overwrite({{.*}} { ptr, double } %tapeArg)
define internal void @f_diamond_overwrite(ptr nocapture %x, i1 %c) noinline {
entry:
  %a = alloca [4 x double], align 8
  %vx = load double, ptr %x, align 8
  store double %vx, ptr %a, align 8
  br i1 %c, label %left, label %right
left:
  %v0 = load double, ptr %a, align 8
  %m = fmul double %v0, %v0
  store double %m, ptr %x, align 8
  br label %merge
right:
  br label %merge
merge:
  store double 2.0, ptr %a, align 8
  %sv = call double @sink_f64(ptr %a)
  store double %sv, ptr %x, align 8
  ret void
}

define void @outer(ptr %x, i1 %c, i64 %i) {
entry:
  call void @f_disjoint(ptr %x)
  call void @f_partial_overlap(ptr %x)
  call void @f_store_inside_load(ptr %x)
  call void @f_adjacent(ptr %x)
  call void @f_unknown_offset(ptr %x, i64 %i)
  call void @f_overwrite_first(ptr %x)
  call void @f_overwrite_last(ptr %x)
  call void @f_diamond_ok(ptr %x, i1 %c)
  call void @f_diamond_overwrite(ptr %x, i1 %c)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %x, align 8
  ret void
}

define void @test(ptr %x, ptr %dx, i1 %c, i64 %i) {
entry:
  call void (...) @__enzyme_autodiff(ptr @outer, ptr %x, ptr %dx, i1 %c, i64 %i)
  ret void
}
