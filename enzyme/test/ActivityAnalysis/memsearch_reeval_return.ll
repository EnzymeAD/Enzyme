; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=0 -enzyme-print-activity -S -o /dev/null 2>&1 | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=0 -enzyme-print-activity -S -o /dev/null 2>&1 | FileCheck %s

; When MEMSEARCH for %slot calls `insertAllFrom` and importing the hypothesis's
; constants re-evaluates %slot into `ConstantValues`, `isConstantValue(%slot)`
; should return `true` immediately rather than a stale `false`.

declare double @__enzyme_autodiff(...)
declare noalias ptr @malloc(i64)

define double @const_slot_reeval({ ptr, i32 } %x, double %y) {
entry:
  %slot = call noalias ptr @malloc(i64 8)
  %xdata = extractvalue { ptr, i32 } %x, 0
  store ptr %xdata, ptr %slot, align 8
  %v = load ptr, ptr %slot, align 8
  store ptr %v, ptr %slot, align 8
  %c = load double, ptr %xdata, align 8
  store double %c, ptr %v, align 8
  %r = fmul double %y, %y
  ret double %r
}

define double @caller({ ptr, i32 } %x, double %y) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @const_slot_reeval, metadata !"enzyme_const", { ptr, i32 } %x, double %y)
  ret double %r
}

; CHECK: %slot = call noalias ptr @malloc(i64 8){{.*}} cv=1 ci=1
; CHECK: %xdata = extractvalue { ptr, i32 } %x, 0 cv=1 ci=1
; CHECK: store ptr %xdata, ptr %slot, align 8 cv=1 ci=1
; CHECK: %v = load ptr, ptr %slot, align 8 cv=1 ci=1
; CHECK: store ptr %v, ptr %slot, align 8 cv=1 ci=1
; CHECK: %c = load double, ptr %xdata, align 8 cv=1 ci=1
; CHECK: store double %c, ptr %v, align 8 cv=1 ci=1
; CHECK: %r = fmul double %y, %y cv=0 ci=0
