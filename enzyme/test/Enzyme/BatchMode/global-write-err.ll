; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -disable-output 2>&1 | FileCheck %s; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -disable-output 2>&1 | FileCheck %s

; Vectorized stores to a mutable GlobalVariable must emit a clean diagnostic
; rather than crashing or silently clobbering lanes.

@g = external global double

declare [2 x double] @__enzyme_batch(...)

define double @write_global(double %x) {
entry:
  store double %x, ptr @g, align 8
  ret double %x
}

define [2 x double] @batch_test(double %x0, double %x1) {
entry:
  %res = call [2 x double] (...) @__enzyme_batch(ptr @write_global, metadata !"enzyme_width", i64 2, metadata !"enzyme_vector", double %x0, double %x1)
  ret [2 x double] %res
}

; CHECK: global variables have to be scalar values
