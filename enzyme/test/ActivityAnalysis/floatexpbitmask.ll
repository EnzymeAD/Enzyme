; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=exp_mask_double -S -o /dev/null | FileCheck %s --check-prefix=MASKD; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=exp_mask_float -S -o /dev/null | FileCheck %s --check-prefix=MASKF; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=exp_shift_double -S -o /dev/null | FileCheck %s --check-prefix=SHIFTD; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=exp_ashr_float -S -o /dev/null | FileCheck %s --check-prefix=ASHRF; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=mantissa_kept -S -o /dev/null | FileCheck %s --check-prefix=ACTIVE; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=shift_keeps_mantissa -S -o /dev/null | FileCheck %s --check-prefix=ACTIVESHIFT; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=packed_vector_shift_active -S -o /dev/null | FileCheck %s --check-prefix=PACKED; fi

; Masking a float to keep only sign/exponent bits or right-shifting out all
; mantissa bits yields a piecewise-constant value (zero derivative), whereas
; keeping any mantissa bit or shifting a packed multi-float integer must remain
; active.

define double @exp_mask_double(double %x) {
entry:
  %bits = bitcast double %x to i64
  %expmask = and i64 %bits, 9218868437227405312
  %pow2 = bitcast i64 %expmask to double
  %res = fmul double %pow2, %x
  ret double %res
}

; MASKD: double %x: icv:0
; MASKD:   %expmask = and i64 %bits, 9218868437227405312: icv:1 ici:1
; MASKD-NEXT:   %pow2 = bitcast i64 %expmask to double: icv:1 ici:1
; MASKD-NEXT:   %res = fmul double %pow2, %x: icv:0 ici:0

define float @exp_mask_float(float %x) {
entry:
  %bits = bitcast float %x to i32
  %signexp = and i32 %bits, -8388608
  %pow2 = bitcast i32 %signexp to float
  %res = fmul float %pow2, %x
  ret float %res
}

; MASKF: float %x: icv:0
; MASKF:   %signexp = and i32 %bits, -8388608: icv:1 ici:1
; MASKF-NEXT:   %pow2 = bitcast i32 %signexp to float: icv:1 ici:1
; MASKF-NEXT:   %res = fmul float %pow2, %x: icv:0 ici:0

define double @exp_shift_double(double %x) {
entry:
  %bits = bitcast double %x to i64
  %exp = lshr i64 %bits, 52
  %pow2 = bitcast i64 %exp to double
  %res = fmul double %pow2, %x
  ret double %res
}

; SHIFTD: double %x: icv:0
; SHIFTD:   %exp = lshr i64 %bits, 52: icv:1 ici:1
; SHIFTD-NEXT:   %pow2 = bitcast i64 %exp to double: icv:1 ici:1
; SHIFTD-NEXT:   %res = fmul double %pow2, %x: icv:0 ici:0

define float @exp_ashr_float(float %x) {
entry:
  %bits = bitcast float %x to i32
  %exp = ashr i32 %bits, 23
  %pow2 = bitcast i32 %exp to float
  %res = fmul float %pow2, %x
  ret float %res
}

; ASHRF: float %x: icv:0
; ASHRF:   %exp = ashr i32 %bits, 23: icv:1 ici:1
; ASHRF-NEXT:   %pow2 = bitcast i32 %exp to float: icv:1 ici:1
; ASHRF-NEXT:   %res = fmul float %pow2, %x: icv:0 ici:0

define double @mantissa_kept(double %x) {
entry:
  %bits = bitcast double %x to i64
  %absbits = and i64 %bits, 9223372036854775807
  %abs = bitcast i64 %absbits to double
  ret double %abs
}

; ACTIVE: double %x: icv:0
; ACTIVE:   %absbits = and i64 %bits, 9223372036854775807: icv:0 ici:0
; ACTIVE-NEXT:   %abs = bitcast i64 %absbits to double: icv:0 ici:0

define double @shift_keeps_mantissa(double %x) {
entry:
  %bits = bitcast double %x to i64
  %shifted = lshr i64 %bits, 51
  %val = bitcast i64 %shifted to double
  %res = fmul double %val, %x
  ret double %res
}

; ACTIVESHIFT: double %x: icv:0
; ACTIVESHIFT:   %shifted = lshr i64 %bits, 51: icv:0 ici:0
; ACTIVESHIFT-NEXT:   %val = bitcast i64 %shifted to double: icv:0 ici:0

define double @packed_vector_shift_active(<2 x double> %v) {
entry:
  %bits = bitcast <2 x double> %v to i128
  %hi = lshr i128 %bits, 64
  %lo = trunc i128 %hi to i64
  %d = bitcast i64 %lo to double
  ret double %d
}

; PACKED: <2 x double> %v: icv:0
; PACKED:   %hi = lshr i128 %bits, 64: icv:0 ici:0
; PACKED-NEXT:   %lo = trunc i128 %hi to i64: icv:0 ici:0
; PACKED-NEXT:   %d = bitcast i64 %lo to double: icv:0 ici:0
