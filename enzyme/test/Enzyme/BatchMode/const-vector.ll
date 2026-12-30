; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -S | FileCheck %s

; ConstantAggregate operands (e.g. ConstantVector with poison) are Constants
; but not ConstantData. InstructionBatcher must preserve them in both regular
; instructions and scalar arguments to defined callees.

declare [2 x double] @__enzyme_batch(...)

define double @helper(double %x, <2 x double> %scale) {
entry:
  %ins = insertelement <2 x double> poison, double %x, i64 0
  %mul = fmul <2 x double> %ins, %scale
  %res = extractelement <2 x double> %mul, i64 0
  ret double %res
}

define double @caller(double %x) {
entry:
  %v0 = insertelement <2 x double> poison, double %x, i64 0
  %v1 = fadd <2 x double> %v0, <double 1.000000e+00, double poison>
  %s = extractelement <2 x double> %v1, i64 0
  %r = call double @helper(double %s, <2 x double> <double 2.000000e+00, double poison>)
  ret double %r
}

define [2 x double] @batch_test(double %x0, double %x1) {
entry:
  %res = call [2 x double] (...) @__enzyme_batch(ptr @caller, metadata !"enzyme_width", i64 2, metadata !"enzyme_vector", double %x0, double %x1)
  ret [2 x double] %res
}

; CHECK-LABEL: define internal [2 x double] @batch_caller([2 x double] %x)
; CHECK: fadd <2 x double> {{%.+}}, <double 1.000000e+00, double poison>
; CHECK: fadd <2 x double> {{%.+}}, <double 1.000000e+00, double poison>
; CHECK: call [2 x double] @batch_helper([2 x double] {{%.+}}, <2 x double> <double 2.000000e+00, double poison>)
; CHECK: ret [2 x double]
