; RUN: rm -rf %t && split-file %s %t
; RUN: sed 's/^target triple = .*/target triple = "nvptx64-nvidia-cuda"/' %t/host.ll > %t/nvptx.ll
; RUN: sed 's/^target triple = .*/target triple = "amdgcn-amd-amdhsa"/' %t/host.ll > %t/amdgpu.ll
; RUN: not %clang -O0 -x ir -Wno-override-module %t/host.ll %loadClangEnzymeIR -mllvm -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -mllvm -poseidon-cache=%t/c -S -emit-llvm -o /dev/null 2>&1 | FileCheck --check-prefix=ERR --implicit-check-not=error: %s
; RUN: not %clang -O0 -x ir -Wno-override-module %t/nvptx.ll %loadClangEnzymeIR -mllvm -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -mllvm -poseidon-cache=%t/nvptx -S -emit-llvm -o /dev/null 2>&1 | FileCheck --check-prefix=ERR --implicit-check-not=error: %s
; RUN: not %clang -O0 -x ir -Wno-override-module %t/amdgpu.ll %loadClangEnzymeIR -mllvm -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -mllvm -poseidon-cache=%t/amdgpu -S -emit-llvm -o /dev/null 2>&1 | FileCheck --check-prefix=ERR --implicit-check-not=error: %s
; RUN: not %clang -O0 -x ir -Wno-override-module %t/host.ll %loadClangEnzymeIR -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/g -S -emit-llvm -o /dev/null 2>&1 | FileCheck --check-prefix=ERR --implicit-check-not=error: %s
; RUN: %clang -O0 -x ir -Wno-override-module %t/host.ll %loadClangEnzymeIR -mllvm -enzyme-enable=0 -S -emit-llvm -o %t/off.ll 2>&1 | FileCheck --check-prefix=OFF --implicit-check-not=warning: %s
; RUN: FileCheck --check-prefix=OFFIR %s < %t/off.ll
; RUN: not %opt %t/invoke_nvptx.ll %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -poseidon-cache=%t/c -disable-output 2>&1 | FileCheck --check-prefix=INVOKE --implicit-check-not=error: %s
; A __poseidon_optimize call that cannot be a site (a variadic function, one
; without a body, a site body reached through an invoke) is an error under a
; profile action and runs as written with a warning otherwise; clang reports
; each once for host and device triples.

; INVOKE: error: <unknown>:0:0: in function k void (ptr): Poseidon: vol at call 0 in k is reached through an invoke, so this call cannot be a Poseidon site

;--- host.ll
target triple = "x86_64-unknown-linux-gnu"

define double @variadic(ptr %p, ...) {
  %x = load double, ptr %p
  %m = fmul double %x, %x
  ret double %m
}

declare double @elsewhere(ptr)

; ERR: error: <unknown>:0:0: in function refused double (ptr): Poseidon: variadic is variadic, so this call cannot be a Poseidon site
; ERR: error: <unknown>:0:0: in function refused double (ptr): Poseidon: elsewhere has no body in this translation unit, so this call cannot be a Poseidon site
; ERR: 2 errors generated.
; OFF: warning: <unknown>:0:0: in function refused double (ptr): Poseidon: variadic is variadic, so this call is not a Poseidon site and runs as written
; OFF: warning: <unknown>:0:0: in function refused double (ptr): Poseidon: elsewhere has no body in this translation unit, so this call is not a Poseidon site and runs as written
; OFF: 2 warnings generated.
; OFFIR-LABEL: define double @refused(ptr %x)
; OFFIR-NEXT: [[R0:%[0-9]+]] = call double (ptr, ...) @variadic(ptr %x)
; OFFIR-NEXT: [[R1:%[0-9]+]] = call double @elsewhere(ptr %x)
; OFFIR-NEXT: %s = fadd double [[R0]], [[R1]]
; OFFIR-NEXT: ret double %s
define double @refused(ptr %x) {
  %r0 = call double (ptr, ...) @__poseidon_optimize(ptr @variadic, ptr %x)
  %r1 = call double (ptr, ...) @__poseidon_optimize(ptr @elsewhere, ptr %x)
  %s = fadd double %r0, %r1
  ret double %s
}

declare double @__poseidon_optimize(ptr, ...)

;--- invoke_nvptx.ll
target triple = "nvptx64-nvidia-cuda"

define internal void @vol.poseidon.k.0(ptr %v) #0 {
  store double 1.0, ptr %v
  ret void
}

define ptx_kernel void @k(ptr %v) personality ptr @personality {
  invoke void @vol.poseidon.k.0(ptr %v)
          to label %done unwind label %cleanup
done:
  ret void
cleanup:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
}

declare i32 @personality(...)

attributes #0 = { "poseidon-site-body"="" }
