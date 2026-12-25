; RUN: %opt < %s %OPnewLoadEnzyme -passes="poseidon" -S 2>&1 | FileCheck %s --implicit-check-not=warning

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str.1 = private unnamed_addr constant [6 x i8] c"other\00", section "llvm.metadata"
@.str.2 = private unnamed_addr constant [4 x i8] c"t.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [2 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @square, ptr @.str, ptr @.str.2, i32 1, ptr null }, { ptr, ptr, ptr, i32, ptr } { ptr @cube, ptr @.str.1, ptr @.str.2, i32 2, ptr null }], section "llvm.metadata"

define double @square(double %x) {
  %y = fmul double %x, %x
  ret double %y
}

define double @cube(double %x) {
  %y = fmul double %x, %x
  %z = fmul double %y, %x
  ret double %z
}

; CHECK: warning: {{.*}}in function square{{.*}}this function is marked poseidon_optimize, but Poseidon does not optimize anything yet; it is left as written
; CHECK: define double @square(double %x)
; CHECK-NEXT:   %y = fmul double %x, %x
; CHECK-NEXT:   ret double %y
