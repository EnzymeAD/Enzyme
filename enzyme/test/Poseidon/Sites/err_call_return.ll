; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -disable-output 2>&1 | FileCheck %s

declare double @f(double)
declare i32 @__poseidon_optimize(ptr, ...)

define i32 @integer(double %x) {
  %y = call i32 (ptr, ...) @__poseidon_optimize(ptr @f, double %x)
  ret i32 %y
}

; CHECK: error: {{.*}}in function integer{{.*}}return type does not match the function to optimize, of type double (double)
