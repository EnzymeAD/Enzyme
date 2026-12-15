; RUN: if [ %llvmver -ge 24 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-unpack" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 24 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-unpack,enzyme" -S | FileCheck %s --check-prefix=LOWER; fi

; At ThinLinkTimeOptimizationEarly the copies the thin link imported are still
; present. @caller was imported for inlining, but not the function it
; differentiates, which only its own module needs. The copy is dropped, so
; Enzyme does not lower its call here. Imported functions without __enzyme_*
; calls keep their bodies.

declare double @__enzyme_autodiff(...)

declare double @f(double)

define available_externally double @caller(double %x) {
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %r
}

define available_externally double @square(double %x) {
  %r = fmul double %x, %x
  ret double %r
}

define double @own(double %x) {
  %r = call double @square(double %x)
  ret double %r
}

define double @g(double %x) {
  %a = call double @caller(double %x)
  %b = call double (...) @__enzyme_autodiff(ptr @own, double %x)
  %r = fadd double %a, %b
  ret double %r
}

; CHECK: declare double @caller(double)
; CHECK: define available_externally double @square(double %x)
; CHECK: define double @g(double %x)
; CHECK: call double (...) @__enzyme_autodiff(ptr @own, double %x)

; LOWER: declare double @caller(double)
; LOWER: define double @g(double %x)
; LOWER-NEXT: %a = call double @caller(double %x)
; LOWER-NEXT: call {{.*}}@diffeown(double %x
