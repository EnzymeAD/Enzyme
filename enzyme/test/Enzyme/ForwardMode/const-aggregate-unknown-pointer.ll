; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Under runtime activity, the shadow of the constant aggregate %agg is a copy of
; it with its floats zeroed. Type analysis knows nothing about the pointer at
; offset 8 (past -enzyme-max-type-offset), so it takes the LLVM type of %agg:
; the pointer stays, rather than being zeroed byte by byte. The shadow box then
; holds the constant object that %agg refers to, not a null pointer
; (EnzymeAD/Enzyme.jl#4142).

declare double @__enzyme_fwddiff(...)
declare ptr @malloc(i64)

define internal double @g(ptr %box) {
  %p = load ptr, ptr %box
  %xp = getelementptr inbounds i8, ptr %box, i64 8
  %x = load double, ptr %xp
  %v = load double, ptr %p
  %m = fmul double %v, %x
  ret double %m
}

define double @f(double %x, { double, ptr } %agg) {
  %a = extractvalue { double, ptr } %agg, 0
  %p = extractvalue { double, ptr } %agg, 1
  %box = call ptr @malloc(i64 16)
  store ptr %p, ptr %box
  %xp = getelementptr inbounds i8, ptr %box, i64 8
  store double %x, ptr %xp
  %r = call double @g(ptr %box)
  %s = fadd double %r, %a
  ret double %s
}

define double @df(double %x, { double, ptr } %agg) {
  %r = call double (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_runtime_activity", double %x, double 1.0, metadata !"enzyme_const", { double, ptr } %agg)
  ret double %r
}

; CHECK: define internal double @fwddiffef(double %x, double %"x'", { double, ptr } %agg)
; CHECK-NEXT:   [[SLOT:%[^ ]+]] = alloca { double, ptr }, align 8
; CHECK-NEXT:   store { double, ptr } %agg, ptr [[SLOT]], align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr [[SLOT]], align 8
; CHECK-NEXT:   [[SHADOW:%[^ ]+]] = load { double, ptr }, ptr [[SLOT]], align 8
; CHECK-NEXT:   %p = extractvalue { double, ptr } %agg, 1
; CHECK-NEXT:   %"p'ipev" = extractvalue { double, ptr } [[SHADOW]], 1
; CHECK-NEXT:   %box = call ptr @malloc(i64 16)
; CHECK-NEXT:   [[SBOX:%[^ ]+]] = call ptr @malloc(i64 16)
; CHECK-NEXT:   store ptr %"p'ipev", ptr [[SBOX]], align 8
; CHECK-NEXT:   store ptr %p, ptr %box, align 8
