; DEFINE: %{opt} = %opt %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; DEFINE:   -poseidon-print -S
; The selection under an accuracy target. Profiles: host profiler.
; RUN: rm -rf %t && split-file %s %t

; Rewrites without error are taken when their accuracy costs, summed with the
; baseline, round to just below zero.
; RUN: env FAKE_HERBIE_DIR=%t/exact %{opt} %t/exact.ll -poseidon-profile-use=%S/Inputs/error_free -poseidon-herbie-arrays=false -poseidon-tau=1e-9 -poseidon-cache=%t/exact/c 2>&1 | FileCheck --check-prefix=EXACT %s

; EXACT: tau=1.000000e-09 {{.*}} rel=0.000000e+00
; EXACT: [poseidon] Applying 4 step(s)
; EXACT-LABEL: define double @preprocess_tester(
; EXACT-NEXT: entry:
; EXACT-NEXT: store double %x, ptr %o1
; EXACT-NEXT: store double %w, ptr %o2
; EXACT-NEXT: store double %z, ptr %o3
; EXACT-NEXT: ret double %y

;--- exact.ll
define double @tester(double %x, double %y, double %z, double %w, ptr %o1, ptr %o2, ptr %o3) #0 {
entry:
  %s = fadd double %x, %y
  %a = fsub double %s, %x
  %b = fsub double %s, %y
  %t = fadd double %z, %w
  %c = fsub double %t, %z
  %d = fsub double %t, %w
  store double %b, ptr %o1, align 8
  store double %c, ptr %o2, align 8
  store double %d, ptr %o3, align 8
  ret double %a
}

define double @site(double %x, double %y, double %z, double %w, ptr %o1, ptr %do1, ptr %o2, ptr %do2, ptr %o3, ptr %do3) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y, double %z, double %w, metadata !"enzyme_dup", ptr %o1, ptr %do1, metadata !"enzyme_dup", ptr %o2, ptr %do2, metadata !"enzyme_dup", ptr %o3, ptr %do3)
  ret double %0
}

declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- exact/answers
r0.json | (FPCore (v0 v1)
r1.json | (FPCore (v2 v3)
none

;--- exact/r0.json
{"tests": [{"bits": 64, "name": "0", "status": "imp-start", "prec": "binary64", "output": "v1", "cost-accuracy": [[1.0, 30.0], [1.0, 0.5, "v1"], []]}, {"bits": 64, "name": "2", "status": "imp-start", "prec": "binary64", "output": "v0", "cost-accuracy": [[1.0, 30.0], [1.0, 0.5, "v0"], []]}]}

;--- exact/r1.json
{"tests": [{"bits": 64, "name": "0", "status": "imp-start", "prec": "binary64", "output": "v3", "cost-accuracy": [[1.0, 30.0], [1.0, 0.5, "v3"], []]}, {"bits": 64, "name": "2", "status": "imp-start", "prec": "binary64", "output": "v2", "cost-accuracy": [[1.0, 30.0], [1.0, 0.5, "v2"], []]}]}
