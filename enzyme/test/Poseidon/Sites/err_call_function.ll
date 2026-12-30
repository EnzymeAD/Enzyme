; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -disable-output 2>&1 | FileCheck %s

declare double @__poseidon_optimize(ptr, ...)

define double @unknown(ptr %f, double %x) {
  %y = call double (ptr, ...) @__poseidon_optimize(ptr %f, double %x)
  ret double %y
}

; CHECK: error: {{.*}}in function unknown{{.*}}failed to find fn to optimize
