; RUN: %opt %s %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -disable-output 2>&1 | FileCheck %s

; Clang records the version of Apple's SDK in the module flag that holds the
; version of CUDA's. Such a module is no host half of a CUDA compile.

target triple = "arm64-apple-macosx14.0.0"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [9 x i8] c"square.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @square, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

; CHECK: warning: <unknown>:0:0: in function square double (double): Poseidon: no profile at
define double @square(double %x) {
  %r = fmul double %x, %x
  ret double %r
}

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 14, i32 0]}
