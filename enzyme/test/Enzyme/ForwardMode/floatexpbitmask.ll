; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(instsimplify,adce)" -enzyme-preopt=false -S | FileCheck %s; fi

declare double @__enzyme_fwddiff(...)

define double @exp_mask_double(double %x) {
entry:
  %bits = bitcast double %x to i64
  %expmask = and i64 %bits, 9218868437227405312
  %pow2 = bitcast i64 %expmask to double
  %res = fmul double %pow2, %x
  ret double %res
}

define double @exp_shift_double(double %x) {
entry:
  %bits = bitcast double %x to i64
  %exp = lshr i64 %bits, 52
  %pow2 = bitcast i64 %exp to double
  %res = fmul double %pow2, %x
  ret double %res
}

define double @d_exp_mask_double(double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @exp_mask_double, metadata !"enzyme_dup", double %x, double %dx)
  ret double %r
}

define double @d_exp_shift_double(double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @exp_shift_double, metadata !"enzyme_dup", double %x, double %dx)
  ret double %r
}

; CHECK: define internal double @fwddiffeexp_mask_double(double %x, double %"x'")
; CHECK: entry:
; CHECK-NEXT:   %bits = bitcast double %x to i64
; CHECK-NEXT:   %expmask = and i64 %bits, 9218868437227405312
; CHECK-NEXT:   %pow2 = bitcast i64 %expmask to double
; CHECK-NEXT:   %[[d1:.+]] = fmul fast double %"x'", %pow2
; CHECK-NEXT:   ret double %[[d1]]

; CHECK: define internal double @fwddiffeexp_shift_double(double %x, double %"x'")
; CHECK: entry:
; CHECK-NEXT:   %bits = bitcast double %x to i64
; CHECK-NEXT:   %exp = lshr i64 %bits, 52
; CHECK-NEXT:   %pow2 = bitcast i64 %exp to double
; CHECK-NEXT:   %[[d2:.+]] = fmul fast double %"x'", %pow2
; CHECK-NEXT:   ret double %[[d2]]
