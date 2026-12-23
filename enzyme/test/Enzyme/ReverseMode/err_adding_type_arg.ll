; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S 2>&1 | FileCheck %s; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S 2>&1 | FileCheck %s

; An active integer argument is passed on to a call. The derivative coming back
; from the call has to be added to that of the argument, but there is no
; floating point type to add it as. The argument is not an instruction, which
; used to make this an llvm_unreachable rather than an error.

define double @inner(i64 %n, double %x) noinline {
entry:
  %c = icmp ult i64 %n, 4
  %s = select i1 %c, double %x, double 0.000000e+00
  %r = fmul double %s, %x
  ret double %r
}

define double @mid(i64 %n, double %x) noinline {
entry:
  %r = call double @inner(i64 %n, double %x)
  ret double %r
}

define { i64, double } @caller(i64 %n, double %x) {
entry:
  %r = call { i64, double } (...) @__enzyme_autodiff(ptr @mid, metadata !"enzyme_out", i64 %n, double %x)
  ret { i64, double } %r
}

declare { i64, double } @__enzyme_autodiff(...)

; CHECK: error: {{.*}}in function preprocess_mid double (i64, double): Enzyme: Cannot deduce adding type of: i64 %n
; CHECK: fn: {{.*}}
; CHECK: define double @preprocess_mid(i64 %n, double %x)
; CHECK: <analysis>
; CHECK: i64 %n: {[-1]:Integer}, intvals: {}
; CHECK: </analysis>
; CHECK-NOT: UNREACHABLE
