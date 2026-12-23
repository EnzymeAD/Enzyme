; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -adce -correlated-propagation -simplifycfg -adce -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,correlated-propagation,%simplifycfg,adce)" -S | FileCheck %s

define dso_local double @integrate_image(double %arg) {
bb:
  br label %bb2

bb2:                                              ; preds = %bb7, %bb
  %maini = phi double [ 1.000000e+00, %bb ], [ %i9, %bb7 ]
  %i3 = phi i32 [ 0, %bb ], [ %i10, %bb7 ]
  %i4 = tail call double @llvm.ceil.f64(double %maini)
  %i5 = fptosi double %i4 to i32
  %i6 = icmp sgt i32 %i5, 0
  br i1 %i6, label %bb12, label %bb7

bb7:                                              ; preds = %bb12, %bb2
  %i8 = phi double [ 0.000000e+00, %bb2 ], [ %i18, %bb12 ]
  %i9 = fmul double %maini, 8.000000e-01
  %i10 = add nuw nsw i32 %i3, 1
  %i11 = icmp eq i32 %i10, 200
  br i1 %i11, label %bb1, label %bb2

bb12:                                             ; preds = %bb12, %bb2
  %i13 = phi i32 [ %i19, %bb12 ], [ 0, %bb2 ]
  %i14 = phi double [ %i18, %bb12 ], [ 0.000000e+00, %bb2 ]
  %i15 = tail call noalias dereferenceable_or_null(8) ptr @malloc(i64 8)
  tail call fastcc void @evaluate_integrand(ptr nonnull noundef %i15, double %arg)
  %i17 = load double, ptr %i15, align 8
  %i18 = fadd double %i14, %i17
  tail call void @free(ptr %i15)
  %i19 = add nuw nsw i32 %i13, 1
  %i20 = icmp eq i32 %i19, %i5
  br i1 %i20, label %bb7, label %bb12

bb1:                                              ; preds = %bb7
  ret double %i8
}

declare double @llvm.ceil.f64(double)
declare dso_local noalias ptr @malloc(i64)

define internal fastcc void @evaluate_integrand(ptr nonnull noundef nocapture writeonly %a0, double %v) {
bb:
  store double %v, ptr %a0, align 8
  ret void
}

declare dso_local void @free(ptr)

define dso_local double @caller(double %a) {
bb:
  %b = tail call double (ptr, ...) @__enzyme_autodiff(ptr @integrate_image, double %a)
  ret double %b
}

declare dso_local double @__enzyme_autodiff(ptr, ...)

; CHECK: define internal { double } @diffeintegrate_image(double %arg, double %differeturn)
; CHECK: remat_enter:
; CHECK:   %"i15'mi" = call noalias nonnull dereferenceable_or_null(8) ptr @malloc(i64 8)
; CHECK:   call fastcc { double } @diffeevaluate_integrand(ptr {{(undef|poison)}}, ptr nonnull %"i15'mi", double %arg)
; CHECK:   call void @free(ptr nonnull %"i15'mi")

; should not contain nonnull/noundef on primal
; CHECK: define internal fastcc void @augmented_evaluate_integrand(ptr {{(nocapture writeonly|writeonly captures\(none\))}} %a0, ptr {{(nocapture|captures\(none\))}} %"a0'", double %v)

; should not contain nonnull/noundef on primal
; CHECK: define internal fastcc { double } @diffeevaluate_integrand(ptr {{(nocapture writeonly|writeonly captures\(none\))}} %a0, ptr {{(nocapture|captures\(none\))}} %"a0'", double %v)
