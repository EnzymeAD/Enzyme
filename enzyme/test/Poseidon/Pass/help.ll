; -help lists the flags a user passes, under their own heading; every other
; flag is listed by -help-hidden only. The accuracy model runs on one thread
; unless -poseidon-threads asks for more (0: every hardware thread).
; RUN: %opt %newLoadEnzyme -help | FileCheck %s
; RUN: %opt %newLoadEnzyme -help-hidden | FileCheck --check-prefix=HIDDEN %s
; RUN: %opt %s %newLoadEnzyme -passes="verify" --print-all-options -disable-output | FileCheck --check-prefix=THREADS %s
; RUN: %opt %s %newLoadEnzyme -passes="verify" -poseidon-threads=0 --print-all-options -disable-output | FileCheck --check-prefix=THREADS-ALL %s

; CHECK-LABEL: Poseidon options:
; CHECK-NOT: -poseidon-{{[a-z-]+}}
; CHECK: --poseidon-cache=<directory>
; CHECK-NEXT: --poseidon-cost-budget=<share>
; CHECK-NEXT: --poseidon-cost-model=<csv>
; CHECK-NEXT: --poseidon-explain=<directory>
; CHECK: --poseidon-kernels=<regex>
; CHECK-NEXT: --poseidon-profile-generate[=<directory>]
; CHECK-NEXT: --poseidon-profile-use[=<directory>]
; CHECK: --poseidon-tau=<error>
; CHECK-NOT: --poseidon-

; HIDDEN-LABEL: Poseidon options:
; HIDDEN: --poseidon-herbie-pre-floor-bits=
; HIDDEN: --poseidon-herbie-processes=
; HIDDEN: --poseidon-print
; HIDDEN: --poseidon-tau=<error>

; THREADS: --poseidon-threads {{ *}}= 1 {{ *}}(default: 1)
; THREADS-ALL: --poseidon-threads {{ *}}= 0 {{ *}}(default: 1)
