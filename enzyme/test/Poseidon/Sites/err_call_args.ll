; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -disable-output 2>&1 | FileCheck %s

declare double @f(double)
declare double @__poseidon_optimize(ptr, ...)

define double @integer(i32 %x) {
  %y = call double (ptr, ...) @__poseidon_optimize(ptr @f, i32 %x)
  ret double %y
}

; CHECK: error: {{.*}}in function integer{{.*}}arguments do not match the parameters of the function to optimize, of type double (double)
