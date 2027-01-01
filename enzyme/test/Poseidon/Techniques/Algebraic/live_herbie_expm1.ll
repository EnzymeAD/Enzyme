; REQUIRES: herbie
; RUN: %opt < %s %newLoadEnzyme -passes="poseidon,poseidon-finalize,function(mem2reg,instsimplify,simplifycfg)" -poseidon-profile-use=%S/Inputs/expm1div_profiles -poseidon-early-prune -poseidon-enable-algebraic=true -poseidon-herbie-binary=%herbie_binary -poseidon-herbie-timeout=300 -poseidon-enable-precision=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache= -poseidon-print -S 2>&1 | FileCheck %s

; Live Herbie on (exp(x) - 1) / x. The binary64 search answers expm1(x) / x
; behind a guard for |x| <= 2^-52, an arm no sample of [-1, 2] reaches, which
; is priced on points drawn inside it; that rewrite and the expm1 rewrite of
; the binary32 search are pinned with their prices and modelled errors. The
; rest depends on the release. The timeout fails the test within minutes when
; Herbie does not answer, which takes seconds; the default waits half an hour
; for each of the two cores.

declare double @llvm.exp.f64(double)

define double @tester(double %x) #0 {
entry:
  %exp = call fast double @llvm.exp.f64(double %x)
  %sub = fsub fast double %exp, 1.0
  %div = fdiv fast double %sub, %x
  ret double %div
}

define double @test_opt(double %x) {
entry:
  %0 = tail call double (double (double)*, ...) @__poseidon_fp_optimize(double (double)* nonnull @tester, double %x, metadata !"poseidon_tau", double 0.5)
  ret double %0
}

declare double @__poseidon_fp_optimize(double (double)*, ...)
attributes #0 = { "target-cpu"="x86-64" }

; CHECK: [poseidon] regime-split candidate: arms (samples:cand/orig mean error) else:1024:{{.*}} then:32:{{.*}} -> {{[0-9.e+-]+}}; (if.f64 (<=.f64 (fabs.f64 v0) #s(literal 1/4503599627370496 binary64)) #s(literal 1 binary64) (/.f64 (expm1.f64 v0) v0))
; CHECK: Initial Expression: (/ (+ (exp v0) -1) v0)
; CHECK: Candidates:
; CHECK: {{^}}-4.857226e-15 4.000000e+02 {{[0-9.e+-]+}} {{[0-9.e+-]+}} (if.f64 (<=.f64 (fabs.f64 v0) #s(literal 1/4503599627370496 binary64)) #s(literal 1 binary64) (/.f64 (expm1.f64 v0) v0)){{$}}
; CHECK: Initial Expression: (/ (+ (exp v0) -1) v0)
; CHECK: Candidates:
; CHECK: {{^}}1.226689e-06 -1.100000e+03 {{[0-9.e+-]+}} {{[0-9.e+-]+}} (/.f32 (expm1.f32 v0) v0){{$}}
; CHECK: [poseidon] Finished optimizing preprocess_tester
; CHECK: define double @preprocess_tester(double %x)
; CHECK: ret double
; CHECK: [poseidon] Herbie answers: 1 fresh, 0 from the cache{{$}}
