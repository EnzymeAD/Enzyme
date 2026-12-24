; RUN: not %opt %s %newLoadEnzyme -passes="poseidon-finalize" -poseidon-profile-generate -disable-output 2>&1 | FileCheck %s

; The profiling runtime is linked into a module of the target it was built for;
; a program for another stops at the compile.

target triple = "x86_64-unknown-linux-musl"

declare void @__poseidon_register_static(ptr, ptr)

define void @f(ptr %name) {
  call void @__poseidon_register_static(ptr %name, ptr %name)
  ret void
}

; CHECK: error: Poseidon: the profiling runtime of this build of Poseidon is for {{[^ ]+}}, and the program is compiled for x86_64-unknown-linux-musl; build Poseidon for that target
