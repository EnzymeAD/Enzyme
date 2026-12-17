; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,function(mem2reg,sroa,instsimplify,%simplifycfg,adce),verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,function(mem2reg,sroa,instsimplify,%simplifycfg,adce),verify" -S | FileCheck %s; fi

; Regression tests for canonicalizing bitwise select idioms into SelectInsts
; during preprocessForClone (e.g. Clang -O0 ext_vector_type ternary lowering).

; 1. Clang -O0 lowering: chained vector bitwise selects with redundant
;    icmp slt (sext cmp), 0 and zeroinitializer false arm.
define void @vec_bitwise_select_o0(ptr %out, ptr %xp, ptr %yp) {
entry:
  %x = load <4 x double>, ptr %xp, align 32
  %y = load <4 x double>, ptr %yp, align 32
  %cmp1 = fcmp ogt <4 x double> %x, %y
  %s1 = sext <4 x i1> %cmp1 to <4 x i64>
  %neg1 = icmp slt <4 x i64> %s1, zeroinitializer
  %m1 = sext <4 x i1> %neg1 to <4 x i64>
  %nm1 = xor <4 x i64> %m1, <i64 -1, i64 -1, i64 -1, i64 -1>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %yi = bitcast <4 x double> %y to <4 x i64>
  %a1 = and <4 x i64> %yi, %nm1
  %b1 = and <4 x i64> %xi, %m1
  %o1 = or <4 x i64> %a1, %b1
  %v1 = bitcast <4 x i64> %o1 to <4 x double>
  %cmp2 = fcmp ogt <4 x double> %x, zeroinitializer
  %s2 = sext <4 x i1> %cmp2 to <4 x i64>
  %neg2 = icmp slt <4 x i64> %s2, zeroinitializer
  %m2 = sext <4 x i1> %neg2 to <4 x i64>
  %nm2 = xor <4 x i64> %m2, <i64 -1, i64 -1, i64 -1, i64 -1>
  %zi = bitcast <4 x double> zeroinitializer to <4 x i64>
  %v1i = bitcast <4 x double> %v1 to <4 x i64>
  %a2 = and <4 x i64> %zi, %nm2
  %b2 = and <4 x i64> %v1i, %m2
  %o2 = or <4 x i64> %a2, %b2
  %res = bitcast <4 x i64> %o2 to <4 x double>
  store <4 x double> %res, ptr %out, align 32
  ret void
}

; 2. Bitwise select using xor instead of or, with sext(not cond) complement.
define void @vec_bitwise_select_xor(ptr %out, <4 x double> %x, <4 x double> %y) {
entry:
  %c = fcmp ogt <4 x double> %x, %y
  %nc = xor <4 x i1> %c, <i1 true, i1 true, i1 true, i1 true>
  %m = sext <4 x i1> %c to <4 x i64>
  %nm = sext <4 x i1> %nc to <4 x i64>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %yi = bitcast <4 x double> %y to <4 x i64>
  %a = and <4 x i64> %xi, %m
  %b = and <4 x i64> %yi, %nm
  %o = xor <4 x i64> %a, %b
  %res = bitcast <4 x i64> %o to <4 x double>
  store <4 x double> %res, ptr %out, align 32
  ret void
}

; 3. Single-sided bitwise mask: bitcast(and(bitcast(x), sext(c))) and ~sext(c).
define void @vec_bitwise_mask_and(ptr %out1, ptr %out2, <4 x double> %x) {
entry:
  %c = fcmp ogt <4 x double> %x, zeroinitializer
  %m = sext <4 x i1> %c to <4 x i64>
  %nm = xor <4 x i64> %m, <i64 -1, i64 -1, i64 -1, i64 -1>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %a1 = and <4 x i64> %xi, %m
  %a2 = and <4 x i64> %xi, %nm
  %r1 = bitcast <4 x i64> %a1 to <4 x double>
  %r2 = bitcast <4 x i64> %a2 to <4 x double>
  store <4 x double> %r1, ptr %out1, align 32
  store <4 x double> %r2, ptr %out2, align 32
  ret void
}

; 4. Nested bitwise select without intermediate bitcast between selects.
define void @vec_bitwise_select_nested(ptr %out, <4 x double> %x, <4 x double> %y, <4 x double> %z) {
entry:
  %c1 = fcmp ogt <4 x double> %x, %y
  %m1 = sext <4 x i1> %c1 to <4 x i64>
  %nm1 = xor <4 x i64> %m1, <i64 -1, i64 -1, i64 -1, i64 -1>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %yi = bitcast <4 x double> %y to <4 x i64>
  %a1 = and <4 x i64> %xi, %m1
  %b1 = and <4 x i64> %yi, %nm1
  %s1 = or <4 x i64> %a1, %b1
  %c2 = fcmp ogt <4 x double> %x, %z
  %m2 = sext <4 x i1> %c2 to <4 x i64>
  %nm2 = xor <4 x i64> %m2, <i64 -1, i64 -1, i64 -1, i64 -1>
  %zi = bitcast <4 x double> %z to <4 x i64>
  %a2 = and <4 x i64> %s1, %m2
  %b2 = and <4 x i64> %zi, %nm2
  %s2 = or <4 x i64> %a2, %b2
  %res = bitcast <4 x i64> %s2 to <4 x double>
  store <4 x double> %res, ptr %out, align 32
  ret void
}

; 5. Loopy-phi vector select reduction written in bitwise form (Clang -O0).
define double @vec_bitwise_select_loop(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi <2 x double> [ zeroinitializer, %entry ], [ %sel, %loop ]
  %p = getelementptr inbounds <2 x double>, ptr %x, i64 %i
  %v = load <2 x double>, ptr %p, align 16
  %c = fcmp ogt <2 x double> %v, %acc
  %sc = sext <2 x i1> %c to <2 x i64>
  %neg = icmp slt <2 x i64> %sc, zeroinitializer
  %m = sext <2 x i1> %neg to <2 x i64>
  %nm = xor <2 x i64> %m, <i64 -1, i64 -1>
  %vi = bitcast <2 x double> %v to <2 x i64>
  %acci = bitcast <2 x double> %acc to <2 x i64>
  %a = and <2 x i64> %acci, %nm
  %b = and <2 x i64> %vi, %m
  %o = or <2 x i64> %a, %b
  %sel = bitcast <2 x i64> %o to <2 x double>
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %e0 = extractelement <2 x double> %sel, i64 0
  %e1 = extractelement <2 x double> %sel, i64 1
  %r = fadd double %e0, %e1
  ret double %r
}

; 6. Forward mode on bitwise select.
define <4 x double> @vec_bitwise_select_fwd(<4 x double> %x, <4 x double> %y) {
entry:
  %c = fcmp ogt <4 x double> %x, %y
  %m = sext <4 x i1> %c to <4 x i64>
  %nm = xor <4 x i64> %m, <i64 -1, i64 -1, i64 -1, i64 -1>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %yi = bitcast <4 x double> %y to <4 x i64>
  %a = and <4 x i64> %xi, %m
  %b = and <4 x i64> %yi, %nm
  %o = or <4 x i64> %a, %b
  %res = bitcast <4 x i64> %o to <4 x double>
  ret <4 x double> %res
}

; 7. Scalar bitwise select (i1 mask -> sext i64 -> bitcast double).
define double @scalar_bitwise_select(double %x, double %y) {
entry:
  %c = fcmp ogt double %x, %y
  %m = sext i1 %c to i64
  %nm = xor i64 %m, -1
  %xi = bitcast double %x to i64
  %yi = bitcast double %y to i64
  %a = and i64 %xi, %m
  %b = and i64 %yi, %nm
  %o = or i64 %a, %b
  %res = bitcast i64 %o to double
  ret double %res
}

declare void @__enzyme_autodiff_o0(...)
declare { [2 x <4 x double>], [2 x <4 x double>] } @__enzyme_autodiff_xor(...)
declare [2 x <4 x double>] @__enzyme_autodiff_and(...)
declare { <4 x double>, <4 x double>, <4 x double> } @__enzyme_autodiff_nested(...)
declare void @__enzyme_autodiff_loop(...)
declare <4 x double> @__enzyme_fwddiff(...)
declare { double, double } @__enzyme_autodiff_scalar(...)

define void @test_o0(ptr %out, ptr %dout0, ptr %dout1, ptr %x, ptr %dx0, ptr %dx1, ptr %y, ptr %dy0, ptr %dy1) {
entry:
  call void (...) @__enzyme_autodiff_o0(ptr @vec_bitwise_select_o0, metadata !"enzyme_width", i64 2, ptr %out, ptr %dout0, ptr %dout1, ptr %x, ptr %dx0, ptr %dx1, ptr %y, ptr %dy0, ptr %dy1)
  ret void
}

define { [2 x <4 x double>], [2 x <4 x double>] } @test_xor(ptr %out, ptr %dout0, ptr %dout1, <4 x double> %x, <4 x double> %y) {
entry:
  %r = call { [2 x <4 x double>], [2 x <4 x double>] } (...) @__enzyme_autodiff_xor(ptr @vec_bitwise_select_xor, metadata !"enzyme_width", i64 2, ptr %out, ptr %dout0, ptr %dout1, <4 x double> %x, <4 x double> %y)
  ret { [2 x <4 x double>], [2 x <4 x double>] } %r
}

define [2 x <4 x double>] @test_and(ptr %out1, ptr %dout1_0, ptr %dout1_1, ptr %out2, ptr %dout2_0, ptr %dout2_1, <4 x double> %x) {
entry:
  %r = call [2 x <4 x double>] (...) @__enzyme_autodiff_and(ptr @vec_bitwise_mask_and, metadata !"enzyme_width", i64 2, ptr %out1, ptr %dout1_0, ptr %dout1_1, ptr %out2, ptr %dout2_0, ptr %dout2_1, <4 x double> %x)
  ret [2 x <4 x double>] %r
}

define { <4 x double>, <4 x double>, <4 x double> } @test_nested(ptr %out, ptr %dout, <4 x double> %x, <4 x double> %y, <4 x double> %z) {
entry:
  %r = call { <4 x double>, <4 x double>, <4 x double> } (...) @__enzyme_autodiff_nested(ptr @vec_bitwise_select_nested, ptr %out, ptr %dout, <4 x double> %x, <4 x double> %y, <4 x double> %z)
  ret { <4 x double>, <4 x double>, <4 x double> } %r
}

define void @test_loop(ptr %x, ptr %dx0, ptr %dx1, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff_loop(ptr @vec_bitwise_select_loop, metadata !"enzyme_width", i64 2, ptr %x, ptr %dx0, ptr %dx1, i64 %n)
  ret void
}

define <4 x double> @test_fwd(<4 x double> %x, <4 x double> %dx, <4 x double> %y, <4 x double> %dy) {
entry:
  %r = call <4 x double> (...) @__enzyme_fwddiff(ptr @vec_bitwise_select_fwd, <4 x double> %x, <4 x double> %dx, <4 x double> %y, <4 x double> %dy)
  ret <4 x double> %r
}

define { double, double } @test_scalar(double %x, double %y) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff_scalar(ptr @scalar_bitwise_select, double %x, double %y)
  ret { double, double } %r
}

; CHECK-LABEL: define internal void @diffe2vec_bitwise_select_o0(ptr {{.*}}%out, [2 x ptr] %"out'", ptr {{.*}}%xp, [2 x ptr] %"xp'", ptr {{.*}}%yp, [2 x ptr] %"yp'")
; CHECK:   %cmp1 = fcmp ogt <4 x double> %x, %y
; CHECK-NEXT:   %v1 = select <4 x i1> %cmp1, <4 x double> %x, <4 x double> %y
; CHECK-NEXT:   %cmp2 = fcmp ogt <4 x double> %x, zeroinitializer
; CHECK-NEXT:   %res = select <4 x i1> %cmp2, <4 x double> %v1, <4 x double> zeroinitializer
; CHECK-NEXT:   store <4 x double> %res, ptr %out, align 32
; CHECK:   select fast <4 x i1> %cmp2, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %cmp2, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %cmp1, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %cmp1, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %cmp1, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}
; CHECK:   select fast <4 x i1> %cmp1, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}
; CHECK:   ret void

; CHECK-LABEL: define internal { [2 x <4 x double>], [2 x <4 x double>] } @diffe2vec_bitwise_select_xor(ptr {{.*}}%out, [2 x ptr] %"out'", <4 x double> %x, <4 x double> %y)
; CHECK:   %c = fcmp ogt <4 x double> %x, %y
; CHECK-NEXT:   %res = select <4 x i1> %c, <4 x double> %x, <4 x double> %y
; CHECK:   select fast <4 x i1> %c, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %c, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}
; CHECK:   select fast <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}

; CHECK-LABEL: define internal { [2 x <4 x double>] } @diffe2vec_bitwise_mask_and(ptr {{.*}}%out1, [2 x ptr] %"out1'", ptr {{.*}}%out2, [2 x ptr] %"out2'", <4 x double> %x)
; CHECK:   %c = fcmp ogt <4 x double> %x, zeroinitializer
; CHECK-NEXT:   %r1 = select <4 x i1> %c, <4 x double> %x, <4 x double> zeroinitializer
; CHECK-NEXT:   %r2 = select <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> %x
; CHECK:   [[D0:%[^ ]+]] = select fast <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}
; CHECK-NEXT:   [[D1:%[^ ]+]] = select fast <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}
; CHECK-NEXT:   [[A0:%[^ ]+]] = fadd fast <4 x double> [[D0]], {{%[^,]+}}
; CHECK-NEXT:   select fast <4 x i1> %c, <4 x double> [[A0]], <4 x double> [[D0]]
; CHECK-NEXT:   [[A1:%[^ ]+]] = fadd fast <4 x double> [[D1]], {{%[^,]+}}
; CHECK-NEXT:   select fast <4 x i1> %c, <4 x double> [[A1]], <4 x double> [[D1]]

; CHECK-LABEL: define internal { <4 x double>, <4 x double>, <4 x double> } @diffevec_bitwise_select_nested(ptr {{.*}}%out, ptr {{.*}}%"out'", <4 x double> %x, <4 x double> %y, <4 x double> %z)
; CHECK:   %c1 = fcmp ogt <4 x double> %x, %y
; CHECK-NEXT:   [[S1:%[a-z0-9_.]+]] = select <4 x i1> %c1, <4 x double> %x, <4 x double> %y
; CHECK-NEXT:   %c2 = fcmp ogt <4 x double> %x, %z
; CHECK-NEXT:   %res = select <4 x i1> %c2, <4 x double> [[S1]], <4 x double> %z
; CHECK:   select fast <4 x i1> %c2, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %c2, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}
; CHECK:   select fast <4 x i1> %c1, <4 x double> {{%[^,]+}}, <4 x double> zeroinitializer
; CHECK:   select fast <4 x i1> %c1, <4 x double> zeroinitializer, <4 x double> {{%[^,]+}}

; CHECK-LABEL: define internal void @diffe2vec_bitwise_select_loop(ptr {{.*}}%x, [2 x ptr] %"x'", i64 %n, [2 x double] %differeturn)
; CHECK: loop:
; CHECK-NEXT:   [[IDX:%[0-9]+]] = phi <2 x i64> [ zeroinitializer, %entry ], [ [[NIDX:%[0-9]+]], %loop ]
; CHECK:   %c = fcmp ogt <2 x double> %v, %acc
; CHECK-NEXT:   [[NIDX]] = select <2 x i1> %c, <2 x i64> {{%[a-z0-9_.]+}}, <2 x i64> [[IDX]]
; CHECK-NEXT:   %sel = select <2 x i1> %c, <2 x double> %v, <2 x double> %acc
; CHECK: invertloop:
; CHECK:   select fast <2 x i1> {{%[0-9]+}}, <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer
; CHECK-NEXT:   select fast <2 x i1> {{%[0-9]+}}, <2 x double> {{%[^,]+}}, <2 x double> zeroinitializer

; CHECK-LABEL: define internal <4 x double> @fwddiffevec_bitwise_select_fwd(<4 x double> %x, <4 x double> %"x'", <4 x double> %y, <4 x double> %"y'")
; CHECK:   %c = fcmp ogt <4 x double> %x, %y
; CHECK-NEXT:   [[FWD:%[^ ]+]] = select {{(fast )?}}<4 x i1> %c, <4 x double> %"x'", <4 x double> %"y'"
; CHECK-NEXT:   ret <4 x double> [[FWD]]

; CHECK-LABEL: define internal { double, double } @diffescalar_bitwise_select(double %x, double %y, double %differeturn)
; CHECK:   %c = fcmp ogt double %x, %y
; CHECK-NEXT:   [[SX:%[^ ]+]] = select fast i1 %c, double %differeturn, double 0.000000e+00
; CHECK-NEXT:   [[SY:%[^ ]+]] = select fast i1 %c, double 0.000000e+00, double %differeturn
