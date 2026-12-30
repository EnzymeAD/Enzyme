; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The derivative reads and writes the shadows, which batch mode passes in an
; array rather than as pointer arguments: it must not stay argmemonly.

define void @f(double* %x, double* %y) #0 {
entry:
  %v = load double, double* %x
  store double %v, double* %y
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @caller(double* %x, double* %dx0, double* %dx1, double* %y, double* %dy0, double* %dy1) {
entry:
  call void (...) @__enzyme_fwddiff(void (double*, double*)* @f, metadata !"enzyme_width", i64 2, double* %x, double* %dx0, double* %dx1, double* %y, double* %dy0, double* %dy1)
  ret void
}

attributes #0 = { argmemonly nounwind }

; CHECK: define internal void @fwddiffe2f({{.*}}) #[[ATTR:[0-9]+]]
; CHECK: attributes #[[ATTR]] = { {{(mustprogress )?}}nounwind }
