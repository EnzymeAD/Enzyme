; RUN: %opt < %s %OPnewLoadEnzyme -passes="poseidon" -disable-output 2>&1 | FileCheck %s --implicit-check-not=warning

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str.1 = private unnamed_addr constant [6 x i8] c"other\00", section "llvm.metadata"
; For AMDGPU, clang casts the function to another address space.
@llvm.global.annotations = appending global [4 x { ptr addrspace(1), ptr, ptr, i32, ptr }] [
  { ptr addrspace(1), ptr, ptr, i32, ptr } { ptr addrspace(1) addrspacecast (ptr @marked to ptr addrspace(1)), ptr @.str, ptr null, i32 1, ptr null },
  { ptr addrspace(1), ptr, ptr, i32, ptr } { ptr addrspace(1) addrspacecast (ptr @marked to ptr addrspace(1)), ptr @.str, ptr null, i32 1, ptr null },
  { ptr addrspace(1), ptr, ptr, i32, ptr } { ptr addrspace(1) addrspacecast (ptr @other to ptr addrspace(1)), ptr @.str.1, ptr null, i32 2, ptr null },
  { ptr addrspace(1), ptr, ptr, i32, ptr } { ptr addrspace(1) addrspacecast (ptr @declared to ptr addrspace(1)), ptr @.str, ptr null, i32 3, ptr null }
], section "llvm.metadata"

; CHECK: warning: {{.*}}in function marked{{.*}}this function is marked poseidon_optimize, but Poseidon does not optimize anything yet; it is left as written
define double @marked(double %x) {
  ret double %x
}

define double @other(double %x) {
  ret double %x
}

declare double @declared(double)
