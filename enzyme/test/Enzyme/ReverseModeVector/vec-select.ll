; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,function(mem2reg,sroa,instsimplify,%simplifycfg,adce),verify" -S | FileCheck %s; fi

; Regression test: batched reverse mode (width > 1) on vector-condition select
; instructions must apply the select per batch lane via applyChainRule, since
; LLVM forbids selecting array-typed [W x <N x T>] shadows with a <N x i1> mask.

define void @vec_select_const(ptr %out, <4 x double> %x) {
entry:
  %c = fcmp ogt <4 x double> %x, zeroinitializer
  %s = select <4 x i1> %c, <4 x double> %x, <4 x double> zeroinitializer
  store <4 x double> %s, ptr %out, align 32
  ret void
}

define void @vec_select_both(ptr %out, <4 x double> %x, <4 x double> %y) {
entry:
  %c = fcmp ogt <4 x double> %x, %y
  %s = select <4 x i1> %c, <4 x double> %x, <4 x double> %y
  store <4 x double> %s, ptr %out, align 32
  ret void
}

declare [2 x <4 x double>] @__enzyme_autodiff_const(...)
declare { [2 x <4 x double>], [2 x <4 x double>] } @__enzyme_autodiff_both(...)

define [2 x <4 x double>] @test_rev_const(ptr %out, ptr %dout0, ptr %dout1, <4 x double> %x) {
entry:
  %r = call [2 x <4 x double>] (...) @__enzyme_autodiff_const(ptr @vec_select_const, metadata !"enzyme_width", i64 2, ptr %out, ptr %dout0, ptr %dout1, <4 x double> %x)
  ret [2 x <4 x double>] %r
}

define { [2 x <4 x double>], [2 x <4 x double>] } @test_rev_both(ptr %out, ptr %dout0, ptr %dout1, <4 x double> %x, <4 x double> %y) {
entry:
  %r = call { [2 x <4 x double>], [2 x <4 x double>] } (...) @__enzyme_autodiff_both(ptr @vec_select_both, metadata !"enzyme_width", i64 2, ptr %out, ptr %dout0, ptr %dout1, <4 x double> %x, <4 x double> %y)
  ret { [2 x <4 x double>], [2 x <4 x double>] } %r
}

; CHECK-LABEL: define internal { [2 x <4 x double>] } @diffe2vec_select_const(ptr {{.*}}%out, [2 x ptr] %"out'", <4 x double> %x)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %c = fcmp ogt <4 x double> %x, zeroinitializer
; CHECK-NEXT:   %s = select <4 x i1> %c, <4 x double> %x, <4 x double> zeroinitializer
; CHECK-NEXT:   store <4 x double> %s, ptr %out, align 32
; CHECK-NEXT:   [[P0:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 0
; CHECK-NEXT:   [[D0:%[a-z0-9_.]+]] = load <4 x double>, ptr [[P0]], align 32
; CHECK-NEXT:   [[P1:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 1
; CHECK-NEXT:   [[D1:%[a-z0-9_.]+]] = load <4 x double>, ptr [[P1]], align 32
; CHECK-NEXT:   [[P0S:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 0
; CHECK-NEXT:   store <4 x double> zeroinitializer, ptr [[P0S]], align 32
; CHECK-NEXT:   [[P1S:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 1
; CHECK-NEXT:   store <4 x double> zeroinitializer, ptr [[P1S]], align 32
; CHECK-NEXT:   [[S0:%[a-z0-9_.]+]] = select fast <4 x i1> %c, <4 x double> [[D0]], <4 x double> zeroinitializer
; CHECK-NEXT:   [[S1:%[a-z0-9_.]+]] = select fast <4 x i1> %c, <4 x double> [[D1]], <4 x double> zeroinitializer
; CHECK-NEXT:   [[I0:%[a-z0-9_.]+]] = insertvalue [2 x <4 x double>] {{(undef|poison)}}, <4 x double> [[S0]], 0
; CHECK-NEXT:   [[I1:%[a-z0-9_.]+]] = insertvalue [2 x <4 x double>] [[I0]], <4 x double> [[S1]], 1
; CHECK-NEXT:   [[RET:%[a-z0-9_.]+]] = insertvalue { [2 x <4 x double>] } {{(undef|poison)}}, [2 x <4 x double>] [[I1]], 0
; CHECK-NEXT:   ret { [2 x <4 x double>] } [[RET]]
; CHECK-NEXT: }

; CHECK-LABEL: define internal { [2 x <4 x double>], [2 x <4 x double>] } @diffe2vec_select_both(ptr {{.*}}%out, [2 x ptr] %"out'", <4 x double> %x, <4 x double> %y)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %c = fcmp ogt <4 x double> %x, %y
; CHECK-NEXT:   %s = select <4 x i1> %c, <4 x double> %x, <4 x double> %y
; CHECK-NEXT:   store <4 x double> %s, ptr %out, align 32
; CHECK-NEXT:   [[BP0:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 0
; CHECK-NEXT:   [[BD0:%[a-z0-9_.]+]] = load <4 x double>, ptr [[BP0]], align 32
; CHECK-NEXT:   [[BP1:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 1
; CHECK-NEXT:   [[BD1:%[a-z0-9_.]+]] = load <4 x double>, ptr [[BP1]], align 32
; CHECK-NEXT:   [[BP0S:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 0
; CHECK-NEXT:   store <4 x double> zeroinitializer, ptr [[BP0S]], align 32
; CHECK-NEXT:   [[BP1S:%[a-z0-9_.]+]] = extractvalue [2 x ptr] %"out'", 1
; CHECK-NEXT:   store <4 x double> zeroinitializer, ptr [[BP1S]], align 32
; CHECK-NEXT:   [[BX0:%[a-z0-9_.]+]] = select fast <4 x i1> %c, <4 x double> [[BD0]], <4 x double> zeroinitializer
; CHECK-NEXT:   [[BX1:%[a-z0-9_.]+]] = select fast <4 x i1> %c, <4 x double> [[BD1]], <4 x double> zeroinitializer
; CHECK-NEXT:   [[BY0:%[a-z0-9_.]+]] = select fast <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> [[BD0]]
; CHECK-NEXT:   [[BY1:%[a-z0-9_.]+]] = select fast <4 x i1> %c, <4 x double> zeroinitializer, <4 x double> [[BD1]]
; CHECK-NEXT:   [[BXI0:%[a-z0-9_.]+]] = insertvalue [2 x <4 x double>] {{(undef|poison)}}, <4 x double> [[BX0]], 0
; CHECK-NEXT:   [[BXI1:%[a-z0-9_.]+]] = insertvalue [2 x <4 x double>] [[BXI0]], <4 x double> [[BX1]], 1
; CHECK-NEXT:   [[BYI0:%[a-z0-9_.]+]] = insertvalue [2 x <4 x double>] {{(undef|poison)}}, <4 x double> [[BY0]], 0
; CHECK-NEXT:   [[BYI1:%[a-z0-9_.]+]] = insertvalue [2 x <4 x double>] [[BYI0]], <4 x double> [[BY1]], 1
; CHECK-NEXT:   [[BRET0:%[a-z0-9_.]+]] = insertvalue { [2 x <4 x double>], [2 x <4 x double>] } {{(undef|poison)}}, [2 x <4 x double>] [[BXI1]], 0
; CHECK-NEXT:   [[BRET1:%[a-z0-9_.]+]] = insertvalue { [2 x <4 x double>], [2 x <4 x double>] } [[BRET0]], [2 x <4 x double>] [[BYI1]], 1
; CHECK-NEXT:   ret { [2 x <4 x double>], [2 x <4 x double>] } [[BRET1]]
; CHECK-NEXT: }
