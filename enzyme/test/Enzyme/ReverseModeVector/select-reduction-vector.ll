; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,function(mem2reg,sroa,instsimplify,%simplifycfg,adce),verify" -S | FileCheck %s; fi

; Regression test: batched reverse mode (width > 1) on a loop that maintains a
; lane-wise vector maximum via a phi + vector select. Both the loop-body select
; adjoint and the active-initial-value preheader adjoint must select per batch
; lane with the <2 x i1> lane mask.

define double @vec_select_loop(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi <2 x double> [ zeroinitializer, %entry ], [ %sel, %loop ]
  %p = getelementptr inbounds <2 x double>, ptr %x, i64 %i
  %v = load <2 x double>, ptr %p, align 16
  %c = fcmp ogt <2 x double> %v, %acc
  %sel = select <2 x i1> %c, <2 x double> %v, <2 x double> %acc
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %e0 = extractelement <2 x double> %sel, i64 0
  %e1 = extractelement <2 x double> %sel, i64 1
  %r = fadd double %e0, %e1
  ret double %r
}

define double @vec_select_loop_init(ptr %x, <2 x double> %init, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi <2 x double> [ %init, %entry ], [ %sel, %loop ]
  %p = getelementptr inbounds <2 x double>, ptr %x, i64 %i
  %v = load <2 x double>, ptr %p, align 16
  %c = fcmp ogt <2 x double> %v, %acc
  %sel = select <2 x i1> %c, <2 x double> %v, <2 x double> %acc
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %e0 = extractelement <2 x double> %sel, i64 0
  %e1 = extractelement <2 x double> %sel, i64 1
  %r = fadd double %e0, %e1
  ret double %r
}

declare void @__enzyme_autodiff_loop(...)
declare [2 x <2 x double>] @__enzyme_autodiff_loop_init(...)

define void @test_rev_loop(ptr %x, ptr %dx0, ptr %dx1, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff_loop(ptr @vec_select_loop, metadata !"enzyme_width", i64 2, ptr %x, ptr %dx0, ptr %dx1, i64 %n)
  ret void
}

define [2 x <2 x double>] @test_rev_loop_init(ptr %x, ptr %dx0, ptr %dx1, <2 x double> %init, i64 %n) {
entry:
  %r = call [2 x <2 x double>] (...) @__enzyme_autodiff_loop_init(ptr @vec_select_loop_init, metadata !"enzyme_width", i64 2, ptr %x, ptr %dx0, ptr %dx1, <2 x double> %init, i64 %n)
  ret [2 x <2 x double>] %r
}

; CHECK-LABEL: define internal void @diffe2vec_select_loop(ptr {{.*}}%x, [2 x ptr] %"x'", i64 %n, [2 x double] %differeturn)
; CHECK: loop:
; CHECK-NEXT:   [[IDX:%[0-9]+]] = phi <2 x i64> [ zeroinitializer, %entry ], [ [[NIDX:%[0-9]+]], %loop ]
; CHECK:   %c = fcmp ogt <2 x double> %v, %acc
; CHECK-NEXT:   [[NIDX]] = select <2 x i1> %c, <2 x i64> {{%[a-z0-9_.]+}}, <2 x i64> [[IDX]]
; CHECK: invertloop:
; CHECK:   %iv.next_unwrap = add nuw nsw i64 %"iv'ac.0", 1
; CHECK:   [[USPLAT:%[a-z0-9_.]+]] = shufflevector <2 x i64> {{%[a-z0-9_.]+}}, <2 x i64> {{(undef|poison)}}, <2 x i32> zeroinitializer
; CHECK-NEXT:   [[ISSEL:%[0-9]+]] = icmp eq <2 x i64> [[NIDX]], [[USPLAT]]
; CHECK-NEXT:   [[DV0:%[0-9]+]] = select fast <2 x i1> [[ISSEL]], <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
; CHECK-NEXT:   [[DV1:%[0-9]+]] = select fast <2 x i1> [[ISSEL]], <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
; CHECK:   [[OLD0:%[0-9]+]] = load <2 x double>, ptr %"p'ipg{{[0-9]*}}_unwrap", align 16
; CHECK-NEXT:   [[NEW0:%[0-9]+]] = fadd fast <2 x double> [[OLD0]], [[DV0]]
; CHECK-NEXT:   store <2 x double> [[NEW0]], ptr %"p'ipg{{[0-9]*}}_unwrap", align 16
; CHECK-NEXT:   [[OLD1:%[0-9]+]] = load <2 x double>, ptr %"p'ipg{{[0-9]*}}_unwrap", align 16
; CHECK-NEXT:   [[NEW1:%[0-9]+]] = fadd fast <2 x double> [[OLD1]], [[DV1]]
; CHECK-NEXT:   store <2 x double> [[NEW1]], ptr %"p'ipg{{[0-9]*}}_unwrap", align 16

; CHECK-LABEL: define internal { [2 x <2 x double>] } @diffe2vec_select_loop_init(ptr {{.*}}%x, [2 x ptr] %"x'", <2 x double> %init, i64 %n, [2 x double] %differeturn)
; CHECK: invertloop:
; CHECK:   %iv.next_unwrap = add nuw nsw i64 %"iv'ac.0", 1
; CHECK:   [[IUSPLAT:%[a-z0-9_.]+]] = shufflevector <2 x i64> {{%[a-z0-9_.]+}}, <2 x i64> {{(undef|poison)}}, <2 x i32> zeroinitializer
; CHECK-NEXT:   [[IISSEL:%[0-9]+]] = icmp eq <2 x i64> {{%[0-9]+}}, [[IUSPLAT]]
; CHECK-NEXT:   select fast <2 x i1> [[IISSEL]], <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
; CHECK-NEXT:   select fast <2 x i1> [[IISSEL]], <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
; CHECK:   [[ISINIT:%[0-9]+]] = icmp eq <2 x i64> {{%[0-9]+}}, zeroinitializer
; CHECK-NEXT:   select fast <2 x i1> [[ISINIT]], <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
; CHECK-NEXT:   select fast <2 x i1> [[ISINIT]], <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
