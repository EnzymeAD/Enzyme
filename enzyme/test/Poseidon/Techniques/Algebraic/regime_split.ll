; DEFINE: %{opt} = %opt < %S/../../Inputs/piecewise_rewrite/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-profile-use=%S/../../Inputs/piecewise_rewrite/profiles -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=true -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh -poseidon-enable-precision=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cost-budget=1e9 -poseidon-print -S
; RUN: rm -rf %t && mkdir -p %t/legacy %t/fixed %t/wide %t/product %t/inside %t/literal && split-file %s %t/herbie
; RUN: env FAKE_HERBIE_DIR=%S/../../Inputs/piecewise_rewrite %{opt} -poseidon-cache=%t/legacy -poseidon-algebraic-min-regime-samples=0 2>&1 \
; RUN:   | FileCheck --check-prefix=LEGACY %s
; RUN: env FAKE_HERBIE_DIR=%S/../../Inputs/piecewise_rewrite %{opt} -poseidon-cache=%t/fixed 2>&1 | FileCheck --check-prefix=FIXED %s
; RUN: env FAKE_HERBIE_DIR=%S/../../Inputs/piecewise_rewrite %{opt} -poseidon-cache=%t/wide -poseidon-algebraic-regime-search-factor=1024 2>&1 \
; RUN:   | FileCheck --check-prefix=WIDE %s
; RUN: env FAKE_HERBIE_DIR=%S/../../Inputs/dp_cache_keys %{opt} -poseidon-cache=%t/product 2>&1 | FileCheck --check-prefix=PRODUCT %s
; RUN: env FAKE_HERBIE_DIR=%t/herbie/inside %{opt} -poseidon-cache=%t/inside 2>&1 | FileCheck --check-prefix=INSIDE %s
; RUN: env FAKE_HERBIE_DIR=%t/herbie/literal %{opt} -poseidon-cache=%t/literal 2>&1 | FileCheck --check-prefix=LITERAL %s

; sqrt(x*x + y*y) - x over x in [1, 2], y in [-1, 1], with Herbie's regime split
; at y <= -0.9998 replayed: that arm returns 0, wrong by ~0.4, and covers 1e-4
; of the profiled box, so priced on the 1024 base samples alone the split looks
; better than the original (LEGACY). The search by rejection leaves the arm
; short of samples, so it is drawn inside its bound on y, priced and rejected
; (FIXED), as it is when a wider search reaches it (WIDE). A split on y * y
; bounds no input, so an arm the search leaves short drops it (PRODUCT). The
; series y * y / (2 * x) under a guard for |y| <= 1e-8, and between two splits
; at -1e-8 and 1e-8, is priced on points drawn in that interval: the arm of the
; inner split is bounded by the outer one too (INSIDE).
; Herbie writes -5e-303 as a 17-digit numerator over a 318-digit denominator,
; which alone overflows a double: the literal is converted as one rational, not
; half by half, so y = 0 stays in its arm (LITERAL).

; LEGACY-NOT: regime-split candidate
; LEGACY: Applying solution for (- (sqrt (+ (* v0 v0) (* v1 v1))) v0) --(0)-> (if.f64
; LEGACY: define double @preprocess_tester
; LEGACY: select

; FIXED: [poseidon] regime-split candidate: arms (samples:cand/orig mean error) else:1024:{{.*}} then:32:{{[0-9.]+}}e-01/{{.*}}; 66560 extra draws; {{.*}} -> {{[0-9.]+}}e-01;
; FIXED-NOT: Applying solution
; FIXED: define double @preprocess_tester
; FIXED-NOT: select
; FIXED: ret double

; WIDE: [poseidon] regime-split candidate: arms (samples:cand/orig mean error) else:1024:{{.*}} then:32:{{[0-9.]+}}e-01/{{.*}} -> {{[0-9.]+}}e-01;
; WIDE-NOT: Applying solution
; WIDE: define double @preprocess_tester
; WIDE-NOT: select
; WIDE: ret double

; PRODUCT: [poseidon] regime-split candidate: arms (samples:cand/orig mean error) else:{{[0-9]+}}:{{.*}} then:{{[0-9]}}:{{.*}} -> dropped (unpriced arm); (if.f64 (<=.f64 (*.f64 v1 v1)
; PRODUCT: Applying solution for (- (sqrt (+ (* v0 v0) (* v1 v1))) v0) --(1)-> (/.f64 (*.f64 v1 v1)
; PRODUCT: define double @preprocess_tester
; PRODUCT-NOT: select
; PRODUCT: ret double

; INSIDE: [poseidon] regime-split candidate: arms (samples:cand/orig mean error) else:1024:{{.*}} then:32:{{.*}}; 66560 extra draws; {{.*}} -> {{[0-9.e+-]+}}; (if.f64 (<=.f64 (fabs.f64 v1)
; INSIDE: [poseidon] regime-split candidate: arms (samples:cand/orig mean error) else:{{[0-9]+}}:{{.*}} then:{{[0-9]+}}:{{.*}} else:{{[0-9]+}}:{{.*}} then:32:{{.*}}; 66560 extra draws; {{.*}} -> {{[0-9.e+-]+}}; (if.f64 (<=.f64 v1
; INSIDE: Applying solution for (- (sqrt (+ (* v0 v0) (* v1 v1))) v0) --(0)-> (if.f64 (<=.f64 (fabs.f64 v1)
; INSIDE: define double @preprocess_tester
; INSIDE: select

; LITERAL: Applying solution for (- (sqrt (+ (* v0 v0) (* v1 v1))) v0) --(0)-> (if.f64
; LITERAL: define double @preprocess_tester
; LITERAL: fcmp ole double %y, -5.000000e-303

;--- inside/results.json
{"tests":[{"bits":64,"name":"0","status":"imp-start","prec":"binary64","output":"(if.f64 (<=.f64 (fabs.f64 v1) #s(literal 1/100000000 binary64)) (/.f64 (*.f64 v1 v1) (*.f64 #s(literal 2 binary64) v0)) (/.f64 (*.f64 v1 v1) (+.f64 (sqrt.f64 (+.f64 (*.f64 v0 v0) (*.f64 v1 v1))) v0)))","cost-accuracy":[[1.0,30.0],[1.5,0.5,"(if.f64 (<=.f64 (fabs.f64 v1) #s(literal 1/100000000 binary64)) (/.f64 (*.f64 v1 v1) (*.f64 #s(literal 2 binary64) v0)) (/.f64 (*.f64 v1 v1) (+.f64 (sqrt.f64 (+.f64 (*.f64 v0 v0) (*.f64 v1 v1))) v0)))"],[[1.6,0.4,"(if.f64 (<=.f64 v1 #s(literal -1/100000000 binary64)) (/.f64 (*.f64 v1 v1) (+.f64 (sqrt.f64 (+.f64 (*.f64 v0 v0) (*.f64 v1 v1))) v0)) (if.f64 (<=.f64 v1 #s(literal 1/100000000 binary64)) (/.f64 (*.f64 v1 v1) (*.f64 #s(literal 2 binary64) v0)) (/.f64 (*.f64 v1 v1) (+.f64 (sqrt.f64 (+.f64 (*.f64 v0 v0) (*.f64 v1 v1))) v0))))"]]]}]}
;--- literal/results.json
{"tests":[{"bits":64,"name":"0","status":"imp-start","prec":"binary64","output":"(if.f64 (<=.f64 v1 #s(literal -1930258305619341/386051661123868214325895970762095083331216144111904370034983364157543830047598546775742309000849007597326427200921653578548066591998660043462778854257084865420374725869305346230443778499781067545394454342790117394565596548890481374012190543459242928201313126587598361115137891035519604744312911050121319319358268243968 binary64)) (/.f64 (*.f64 v1 v1) (+.f64 (hypot.f64 v0 v1) v0)) (/.f64 (*.f64 v1 v1) (+.f64 (sqrt.f64 (+.f64 (*.f64 v0 v0) (*.f64 v1 v1))) v0)))","cost-accuracy":[[1.0,30.0],[1.5,0.5,"(if.f64 (<=.f64 v1 #s(literal -1930258305619341/386051661123868214325895970762095083331216144111904370034983364157543830047598546775742309000849007597326427200921653578548066591998660043462778854257084865420374725869305346230443778499781067545394454342790117394565596548890481374012190543459242928201313126587598361115137891035519604744312911050121319319358268243968 binary64)) (/.f64 (*.f64 v1 v1) (+.f64 (hypot.f64 v0 v1) v0)) (/.f64 (*.f64 v1 v1) (+.f64 (sqrt.f64 (+.f64 (*.f64 v0 v0) (*.f64 v1 v1))) v0)))"],[]]}]}
