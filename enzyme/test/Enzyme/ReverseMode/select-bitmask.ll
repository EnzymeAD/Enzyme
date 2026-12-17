; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Without optimization, Clang selects between the lanes of ext_vector_type
; vectors with a bit mask, on floats cast to integers. Enzyme knows neither the
; type nor the derivative of the masked bits, and has to see the select in it.
; The functions below are what Clang makes, up to mem2reg, of
;
;   typedef double v4d __attribute__((ext_vector_type(4)));
;   v4d sel(v4d x, v4d y) { return (x > y) ? x * x : y; }
;   v4d relu(v4d x) { return (x > 0.0) ? x : 0.0; }

define <4 x double> @sel(<4 x double> %x, <4 x double> %y) {
entry:
  %cmp = fcmp ogt <4 x double> %x, %y
  %sext = sext <4 x i1> %cmp to <4 x i64>
  %mul = fmul <4 x double> %x, %x
  %msb = icmp slt <4 x i64> %sext, zeroinitializer
  %mask = sext <4 x i1> %msb to <4 x i64>
  %not = xor <4 x i64> %mask, <i64 -1, i64 -1, i64 -1, i64 -1>
  %yi = bitcast <4 x double> %y to <4 x i64>
  %muli = bitcast <4 x double> %mul to <4 x i64>
  %andy = and <4 x i64> %yi, %not
  %andmul = and <4 x i64> %muli, %mask
  %cond = or <4 x i64> %andy, %andmul
  %res = bitcast <4 x i64> %cond to <4 x double>
  ret <4 x double> %res
}

; The zero is a constant of the integer type, rather than a cast to it.
define <4 x double> @relu(<4 x double> %x) {
entry:
  %cmp = fcmp ogt <4 x double> %x, zeroinitializer
  %sext = sext <4 x i1> %cmp to <4 x i64>
  %msb = icmp slt <4 x i64> %sext, zeroinitializer
  %mask = sext <4 x i1> %msb to <4 x i64>
  %not = xor <4 x i64> %mask, <i64 -1, i64 -1, i64 -1, i64 -1>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %and0 = and <4 x i64> zeroinitializer, %not
  %andx = and <4 x i64> %xi, %mask
  %cond = or <4 x i64> %and0, %andx
  %res = bitcast <4 x i64> %cond to <4 x double>
  ret <4 x double> %res
}

; If relu is always_inline, Clang's inliner simplifies the masked zero away,
; and likewise that of (x > 0.0) ? 0.0 : x.
define <4 x double> @keep(<4 x double> %x) {
entry:
  %cmp = fcmp ogt <4 x double> %x, zeroinitializer
  %mask = sext <4 x i1> %cmp to <4 x i64>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %and = and <4 x i64> %xi, %mask
  %res = bitcast <4 x i64> %and to <4 x double>
  ret <4 x double> %res
}

define <4 x double> @drop(<4 x double> %x) {
entry:
  %cmp = fcmp ogt <4 x double> %x, zeroinitializer
  %mask = sext <4 x i1> %cmp to <4 x i64>
  %not = xor <4 x i64> %mask, <i64 -1, i64 -1, i64 -1, i64 -1>
  %xi = bitcast <4 x double> %x to <4 x i64>
  %and = and <4 x i64> %xi, %not
  %res = bitcast <4 x i64> %and to <4 x double>
  ret <4 x double> %res
}

; A mask that is applied by hand may be kept in a variable.
define <4 x double> @var(<4 x double> %x) {
entry:
  %m = alloca <4 x i64>, align 32
  %cmp = fcmp ogt <4 x double> %x, zeroinitializer
  %sext = sext <4 x i1> %cmp to <4 x i64>
  store <4 x i64> %sext, ptr %m, align 32
  %xi = bitcast <4 x double> %x to <4 x i64>
  %mask = load <4 x i64>, ptr %m, align 32
  %and = and <4 x i64> %xi, %mask
  %res = bitcast <4 x i64> %and to <4 x double>
  ret <4 x double> %res
}

declare { <4 x double>, <4 x double> } @__enzyme_autodiff2(...)
declare <4 x double> @__enzyme_autodiff(...)

define { <4 x double>, <4 x double> } @dsel(<4 x double> %x, <4 x double> %y) {
entry:
  %r = call { <4 x double>, <4 x double> } (...) @__enzyme_autodiff2(ptr @sel, <4 x double> %x, <4 x double> %y)
  ret { <4 x double>, <4 x double> } %r
}

define <4 x double> @drelu(<4 x double> %x) {
entry:
  %r = call <4 x double> (...) @__enzyme_autodiff(ptr @relu, <4 x double> %x)
  ret <4 x double> %r
}

define <4 x double> @dkeep(<4 x double> %x) {
entry:
  %r = call <4 x double> (...) @__enzyme_autodiff(ptr @keep, <4 x double> %x)
  ret <4 x double> %r
}

define <4 x double> @ddrop(<4 x double> %x) {
entry:
  %r = call <4 x double> (...) @__enzyme_autodiff(ptr @drop, <4 x double> %x)
  ret <4 x double> %r
}

define <4 x double> @dvar(<4 x double> %x) {
entry:
  %r = call <4 x double> (...) @__enzyme_autodiff(ptr @var, <4 x double> %x)
  ret <4 x double> %r
}

; The condition is the sign of the extended compare, which instsimplify makes
; the compare of as of LLVM 16.

; CHECK: define internal { <4 x double>, <4 x double> } @diffesel(<4 x double> %x, <4 x double> %y, <4 x double> %differeturn)
; CHECK:   [[DMUL:%.+]] = select fast <4 x i1> [[C:%msb|%cmp]], <4 x double> %differeturn, <4 x double> zeroinitializer
; CHECK-NEXT:   [[DY:%.+]] = select fast <4 x i1> [[C]], <4 x double> zeroinitializer, <4 x double> %differeturn
; CHECK-NEXT:   [[DX0:%.+]] = fmul fast <4 x double> [[DMUL]], %x
; CHECK-NEXT:   [[DX1:%.+]] = fmul fast <4 x double> [[DMUL]], %x
; CHECK-NEXT:   [[DX:%.+]] = fadd fast <4 x double> [[DX0]], [[DX1]]
; CHECK-NEXT:   [[RET0:%.+]] = insertvalue { <4 x double>, <4 x double> } {{(undef|poison)}}, <4 x double> [[DX]], 0
; CHECK-NEXT:   [[RET1:%.+]] = insertvalue { <4 x double>, <4 x double> } [[RET0]], <4 x double> [[DY]], 1
; CHECK-NEXT:   ret { <4 x double>, <4 x double> } [[RET1]]

; CHECK: define internal { <4 x double> } @differelu(<4 x double> %x, <4 x double> %differeturn)
; CHECK:   [[DX:%.+]] = select fast <4 x i1> {{%msb|%cmp}}, <4 x double> %differeturn, <4 x double> zeroinitializer
; CHECK-NEXT:   [[RET:%.+]] = insertvalue { <4 x double> } {{(undef|poison)}}, <4 x double> [[DX]], 0
; CHECK-NEXT:   ret { <4 x double> } [[RET]]

; CHECK: define internal { <4 x double> } @diffekeep(<4 x double> %x, <4 x double> %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cmp = fcmp ogt <4 x double> %x, zeroinitializer
; CHECK-NEXT:   [[DX:%.+]] = select fast <4 x i1> %cmp, <4 x double> %differeturn, <4 x double> zeroinitializer
; CHECK-NEXT:   [[RET:%.+]] = insertvalue { <4 x double> } {{(undef|poison)}}, <4 x double> [[DX]], 0
; CHECK-NEXT:   ret { <4 x double> } [[RET]]

; CHECK: define internal { <4 x double> } @diffedrop(<4 x double> %x, <4 x double> %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cmp = fcmp ogt <4 x double> %x, zeroinitializer
; CHECK-NEXT:   [[DX:%.+]] = select fast <4 x i1> %cmp, <4 x double> zeroinitializer, <4 x double> %differeturn
; CHECK-NEXT:   [[RET:%.+]] = insertvalue { <4 x double> } {{(undef|poison)}}, <4 x double> [[DX]], 0
; CHECK-NEXT:   ret { <4 x double> } [[RET]]

; CHECK: define internal { <4 x double> } @diffevar(<4 x double> %x, <4 x double> %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cmp = fcmp ogt <4 x double> %x, zeroinitializer
; CHECK-NEXT:   [[DX:%.+]] = select fast <4 x i1> %cmp, <4 x double> %differeturn, <4 x double> zeroinitializer
; CHECK-NEXT:   [[RET:%.+]] = insertvalue { <4 x double> } {{(undef|poison)}}, <4 x double> [[DX]], 0
; CHECK-NEXT:   ret { <4 x double> } [[RET]]
