; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; Verify ForwardingStoreIndex in computeForwardingProperties preserves exact
; promotion decisions for disjoint vs overlapping constant-offset accesses,
; memset ordering, and diamond CFG reachability.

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

; Case 1: memset before disjoint stores/loads -> promotable (no NotPromotable).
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

; Case 2: partial byte overlap (load float at +4, store <2 x float> at +0 after)
; -> NOT promotable.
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

; Case 3: adjacent non-overlapping (load float at +4, store float at +8 after)
; -> promotable.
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

; Case 4: diamond CFG where store in unreachable sibling does NOT block promotion.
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

; Case 5: diamond CFG where store in reachable merge blocks promotion.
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

define void @outer(ptr %x, i1 %c) {
entry:
  call void @f_disjoint(ptr %x)
  call void @f_partial_overlap(ptr %x)
  call void @f_adjacent(ptr %x)
  call void @f_diamond_ok(ptr %x, i1 %c)
  call void @f_diamond_overwrite(ptr %x, i1 %c)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %x, align 8
  ret void
}

define void @test(ptr %x, ptr %dx, i1 %c) {
entry:
  call void (...) @__enzyme_autodiff(ptr @outer, ptr %x, ptr %dx, i1 %c)
  ret void
}

; f_diamond_overwrite and f_partial_overlap must NOT rematerialize %a (so their
; augmented forward passes keep %a in the tape as `{ ptr, ... }`).
; f_diamond_ok, f_adjacent, and f_disjoint MUST rematerialize %a (so their
; augmented forward passes return only the scalar stored value, with no ptr).
; CHECK-DAG: define internal { ptr, double } @augmented_f_diamond_overwrite(
; CHECK-DAG: define internal double @augmented_f_diamond_ok(
; CHECK-DAG: define internal float @augmented_f_adjacent(
; CHECK-DAG: define internal { ptr, float } @augmented_f_partial_overlap(
; CHECK-DAG: define internal double @augmented_f_disjoint(
; CHECK-DAG: define internal void @diffef_diamond_overwrite({{.*}} { ptr, double } %tapeArg)
; CHECK-DAG: define internal void @diffef_diamond_ok({{.*}} double %vx)
; CHECK-DAG: define internal void @diffef_adjacent({{.*}} float %xf)
; CHECK-DAG: define internal void @diffef_partial_overlap({{.*}} { ptr, float } %tapeArg)
; CHECK-DAG: define internal void @diffef_disjoint({{.*}} double %vx)
