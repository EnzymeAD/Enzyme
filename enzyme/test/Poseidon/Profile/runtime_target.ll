; REQUIRES: host-runtime
; RUN: not %opt %s %newLoadEnzyme -passes="poseidon-finalize" -poseidon-profile-generate -disable-output 2>&1 | FileCheck %s
; RUN: %opt %s %newLoadEnzyme -passes="poseidon-finalize" -S | FileCheck --check-prefix=PLAIN %s

; The profiling runtime is linked into a module of the target it was built for;
; a program for another stops at the compile, unless it generates no profile.

target triple = "x86_64-unknown-linux-musl"

declare void @__poseidon_register_static(ptr, ptr)

declare extern_weak void @__poseidon_metric(ptr, double)

define void @f(ptr %name) {
  call void @__poseidon_register_static(ptr %name, ptr %name)
  ret void
}

; CHECK: error: Poseidon: the runtime this build of Poseidon carries is for {{[^ ]+}}, and the program is compiled for x86_64-unknown-linux-musl; build Poseidon for that target
; PLAIN: declare extern_weak void @__poseidon_metric(ptr, double)
