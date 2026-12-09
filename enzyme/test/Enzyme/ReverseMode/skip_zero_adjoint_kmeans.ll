; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-postopt -enzyme-skip-zero-adjoint-loops -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-postopt -S | FileCheck %s --check-prefix=NOSKIP; fi

; The k-means objective: the sum over points of the squared distance to the
; closest centroid. The reverse of the `min` gives every centroid but the
; closest one a zero adjoint, so with -enzyme-skip-zero-adjoint-loops the
; reverse of the distance loop only runs for the closest centroid.
define double @kmin(i32 %n, i32 %k, i32 %d, ptr noalias %pts, ptr noalias %c) {
entry:
  %cmp14 = icmp sgt i32 %n, 0
  br i1 %cmp14, label %for.cond1.preheader.lr.ph, label %for.cond.cleanup

for.cond1.preheader.lr.ph:                        ; preds = %entry
  %cmp211 = icmp sgt i32 %k, 0
  %cmp6.i = icmp sgt i32 %d, 0
  %wide.trip.count.i = zext i32 %d to i64
  %0 = sext i32 %d to i64
  %wide.trip.count24 = zext i32 %n to i64
  %wide.trip.count = zext i32 %k to i64
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %for.cond1.preheader.lr.ph, %for.cond.cleanup3
  %indvars.iv20 = phi i64 [ 0, %for.cond1.preheader.lr.ph ], [ %indvars.iv.next21, %for.cond.cleanup3 ]
  %cost.016 = phi double [ 0.000000e+00, %for.cond1.preheader.lr.ph ], [ %add, %for.cond.cleanup3 ]
  br i1 %cmp211, label %for.body4.lr.ph, label %for.cond.cleanup3

for.body4.lr.ph:                                  ; preds = %for.cond1.preheader
  %1 = mul nsw i64 %indvars.iv20, %0
  %arrayidx = getelementptr inbounds double, ptr %pts, i64 %1
  br label %for.body4

for.cond.cleanup:                                 ; preds = %for.cond.cleanup3, %entry
  %cost.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %add, %for.cond.cleanup3 ]
  ret double %cost.0.lcssa

for.cond.cleanup3:                                ; preds = %dist2.exit, %for.cond1.preheader
  %best.0.lcssa = phi double [ 0x7FF0000000000000, %for.cond1.preheader ], [ %cond, %dist2.exit ]
  %add = fadd double %cost.016, %best.0.lcssa
  %indvars.iv.next21 = add nuw nsw i64 %indvars.iv20, 1
  %exitcond25.not = icmp eq i64 %indvars.iv.next21, %wide.trip.count24
  br i1 %exitcond25.not, label %for.cond.cleanup, label %for.cond1.preheader

for.body4:                                        ; preds = %for.body4.lr.ph, %dist2.exit
  %indvars.iv = phi i64 [ 0, %for.body4.lr.ph ], [ %indvars.iv.next, %dist2.exit ]
  %best.012 = phi double [ 0x7FF0000000000000, %for.body4.lr.ph ], [ %cond, %dist2.exit ]
  %2 = mul nsw i64 %indvars.iv, %0
  %arrayidx7 = getelementptr inbounds double, ptr %c, i64 %2
  br i1 %cmp6.i, label %for.body.i, label %dist2.exit

for.body.i:                                       ; preds = %for.body4, %for.body.i
  %indvars.iv.i = phi i64 [ %indvars.iv.next.i, %for.body.i ], [ 0, %for.body4 ]
  %s.08.i = phi double [ %5, %for.body.i ], [ 0.000000e+00, %for.body4 ]
  %arrayidx.i = getelementptr inbounds double, ptr %arrayidx, i64 %indvars.iv.i
  %3 = load double, ptr %arrayidx.i, align 8
  %arrayidx2.i = getelementptr inbounds double, ptr %arrayidx7, i64 %indvars.iv.i
  %4 = load double, ptr %arrayidx2.i, align 8
  %sub.i = fsub double %3, %4
  %sq.i = fmul double %sub.i, %sub.i
  %5 = fadd double %s.08.i, %sq.i
  %indvars.iv.next.i = add nuw nsw i64 %indvars.iv.i, 1
  %exitcond.not.i = icmp eq i64 %indvars.iv.next.i, %wide.trip.count.i
  br i1 %exitcond.not.i, label %dist2.exit, label %for.body.i

dist2.exit:                                       ; preds = %for.body.i, %for.body4
  %s.0.lcssa.i = phi double [ 0.000000e+00, %for.body4 ], [ %5, %for.body.i ]
  %cmp8 = fcmp olt double %s.0.lcssa.i, %best.012
  %cond = select i1 %cmp8, double %s.0.lcssa.i, double %best.012
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup3, label %for.body4
}

define void @dkmin(i32 %n, i32 %k, i32 %d, ptr %pts, ptr %c, ptr %dc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @kmin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", i32 %d, metadata !"enzyme_const", ptr %pts, ptr %c, ptr %dc)
  ret void
}

declare void @__enzyme_autodiff(...)

; The reverse of the distance loop accumulates `select(c, x, -0.0)` into the
; shadow of the centroid, and is skipped when `c` is false.
; CHECK-LABEL: define void @dkmin(
; CHECK: select i1 [[C:%[0-9]+]], double %{{.+}}, double -0.000000e+00
; CHECK: [[C]] = icmp eq i64
; CHECK: br i1 [[C]], label %invertfor.body.i.i, label %invertfor.body4.i

; NOSKIP-LABEL: define void @dkmin(
; NOSKIP: select i1 %{{[0-9]+}}, double %{{.+}}, double -0.000000e+00
; NOSKIP-NOT: br i1 %{{[0-9]+}}, label %invertfor.body.i.i, label %invertfor.body4.i
