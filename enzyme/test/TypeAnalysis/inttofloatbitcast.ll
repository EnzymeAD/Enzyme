; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=exp2_k -S -o /dev/null | FileCheck %s --check-prefix=EXP2K; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=exp2_exponent -S -o /dev/null | FileCheck %s --check-prefix=EXP2EXP; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_arg -S -o /dev/null | FileCheck %s --check-prefix=REINTARG; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_zext -S -o /dev/null | FileCheck %s --check-prefix=REINTZEXT; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_select_arg -S -o /dev/null | FileCheck %s --check-prefix=REINTSEL; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_select_two_ints -S -o /dev/null | FileCheck %s --check-prefix=REINTSEL2; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_phi_mixed -S -o /dev/null | FileCheck %s --check-prefix=REINTMIX; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_or_arg -S -o /dev/null | FileCheck %s --check-prefix=REINTOR; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reinterpret_xor_arg -S -o /dev/null | FileCheck %s --check-prefix=REINTXOR; fi

; Integer expressions whose bits are reinterpreted as floating-point values
; (such as exp2(::Int64) constructing powers of two via `1 << (k + 1074)` or
; bitcasting an integer argument/extension) must not trigger a strict-aliasing
; Integer-vs-Float conflict in TypeAnalysis.

declare double @llvm.fabs.f64(double)
declare i64 @llvm.ctlz.i64(i64, i1 immarg)

define double @exp2_k(double %x, i64 %k) {
top:
  %0 = icmp slt i64 %k, 1024
  br i1 %0, label %L4, label %L15

L4:
  %1 = icmp sgt i64 %k, -1023
  br i1 %1, label %L11, label %L6

L6:
  %2 = add nsw i64 %k, 1074
  %3 = shl nuw nsw i64 1, %2
  %4 = icmp ugt i64 %2, 63
  %5 = select i1 %4, i64 0, i64 %3
  %bitcast_coercion = bitcast i64 %5 to double
  br label %L15

L11:
  %6 = shl nsw i64 %k, 52
  %7 = add nsw i64 %6, 4607182418800017408
  %bitcast_coercion1 = bitcast i64 %7 to double
  br label %L15

L15:
  %value_phi = phi double [ %bitcast_coercion, %L6 ], [ %bitcast_coercion1, %L11 ], [ 0x7FF0000000000000, %top ]
  %8 = fmul double %value_phi, %x
  ret double %8
}

; EXP2K: exp2_k - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{}
; EXP2K:   %2 = add nsw i64 %k, 1074: {[-1]:Integer}
; EXP2K-NEXT:   %3 = shl nuw nsw i64 1, %2: {[-1]:Anything}
; EXP2K-NEXT:   %4 = icmp ugt i64 %2, 63: {[-1]:Integer}
; EXP2K-NEXT:   %5 = select i1 %4, i64 0, i64 %3: {[-1]:Anything}
; EXP2K-NEXT:   %bitcast_coercion = bitcast i64 %5 to double: {[-1]:Anything}
; EXP2K:   %value_phi = phi double [ %bitcast_coercion, %L6 ], [ %bitcast_coercion1, %L11 ], [ {{(\+inf|0x7FF0000000000000)}}, %top ]: {[-1]:Float@double}
; EXP2K-NEXT:   %8 = fmul double %value_phi, %x: {[-1]:Float@double}

define double @exp2_exponent(double %x) {
top:
  %0 = call double @llvm.fabs.f64(double %x)
  %1 = bitcast double %0 to i64
  %2 = and i64 %1, 9218868437227405312
  %3 = icmp ugt i64 %1, 4503599627370495
  br i1 %3, label %L46, label %L37

L37:
  %4 = call i64 @llvm.ctlz.i64(i64 %1, i1 true)
  %5 = xor i64 %4, 63
  %6 = shl nuw nsw i64 1, %5
  br label %L46

L46:
  %value_phi3.in = phi i64 [ %6, %L37 ], [ %2, %top ]
  %value_phi3 = bitcast i64 %value_phi3.in to double
  %7 = fmul double %value_phi3, %x
  ret double %7
}

; EXP2EXP: exp2_exponent - {[-1]:Float@double} |{[-1]:Float@double}:{}
; EXP2EXP:   %4 = call i64 @llvm.ctlz.i64(i64 %1, i1 true): {[-1]:Integer}
; EXP2EXP-NEXT:   %5 = xor i64 %4, 63: {[-1]:Integer}
; EXP2EXP-NEXT:   %6 = shl nuw nsw i64 1, %5: {[-1]:Anything}
; EXP2EXP:   %value_phi3.in = phi i64 [ %6, %L37 ], [ %2, %top ]: {[-1]:Float@double}
; EXP2EXP-NEXT:   %value_phi3 = bitcast i64 %value_phi3.in to double: {[-1]:Float@double}

define double @reinterpret_arg(double %x, i64 %k) {
entry:
  %bc = bitcast i64 %k to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTARG: reinterpret_arg - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{}
; REINTARG-NEXT: double %x: {[-1]:Float@double}
; REINTARG-NEXT: i64 %k: {[-1]:Integer}
; REINTARG-NEXT: entry
; REINTARG-NEXT:   %bc = bitcast i64 %k to double: {[-1]:Float@double}
; REINTARG-NEXT:   %r = fmul double %x, %bc: {[-1]:Float@double}

define double @reinterpret_zext(double %x, i32 %u) {
entry:
  %z = zext i32 %u to i64
  %bc = bitcast i64 %z to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTZEXT: reinterpret_zext - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{}
; REINTZEXT-NEXT: double %x: {[-1]:Float@double}
; REINTZEXT-NEXT: i32 %u: {[-1]:Integer}
; REINTZEXT-NEXT: entry
; REINTZEXT-NEXT:   %z = zext i32 %u to i64: {[-1]:Anything}
; REINTZEXT-NEXT:   %bc = bitcast i64 %z to double: {[-1]:Anything}
; REINTZEXT-NEXT:   %r = fmul double %x, %bc: {[-1]:Float@double}

define double @reinterpret_select_arg(double %x, i1 %c, i64 %k) {
entry:
  %sel = select i1 %c, i64 0, i64 %k
  %bc = bitcast i64 %sel to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTSEL: reinterpret_select_arg - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{} {[-1]:Integer}:{}
; REINTSEL-NEXT: double %x: {[-1]:Float@double}
; REINTSEL-NEXT: i1 %c: {[-1]:Integer}
; REINTSEL-NEXT: i64 %k: {[-1]:Integer}
; REINTSEL-NEXT: entry
; REINTSEL-NEXT:   %sel = select i1 %c, i64 0, i64 %k: {[-1]:Float@double}
; REINTSEL-NEXT:   %bc = bitcast i64 %sel to double: {[-1]:Float@double}

define double @reinterpret_select_two_ints(double %x, i1 %c, i64 %a, i64 %b) {
entry:
  %sel = select i1 %c, i64 %a, i64 %b
  %bc = bitcast i64 %sel to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTSEL2: reinterpret_select_two_ints - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{} {[-1]:Integer}:{} {[-1]:Integer}:{}
; REINTSEL2-NEXT: double %x: {[-1]:Float@double}
; REINTSEL2-NEXT: i1 %c: {[-1]:Integer}
; REINTSEL2-NEXT: i64 %a: {[-1]:Integer}
; REINTSEL2-NEXT: i64 %b: {[-1]:Integer}
; REINTSEL2-NEXT: entry
; REINTSEL2-NEXT:   %sel = select i1 %c, i64 %a, i64 %b: {[-1]:Anything}
; REINTSEL2-NEXT:   %bc = bitcast i64 %sel to double: {[-1]:Anything}
; REINTSEL2-NEXT:   %r = fmul double %x, %bc: {[-1]:Float@double}

define double @reinterpret_phi_mixed(double %x, i1 %c, ptr %p, i64 %k) {
entry:
  br i1 %c, label %bb1, label %bb2

bb1:
  %loaded = load i64, ptr %p, align 8
  br label %merge

bb2:
  %shifted = shl nuw nsw i64 1, %k
  br label %merge

merge:
  %phi = phi i64 [ %loaded, %bb1 ], [ %shifted, %bb2 ]
  %bc = bitcast i64 %phi to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTMIX: reinterpret_phi_mixed - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{} {[-1]:Pointer, [-1,0]:Float@double}:{} {[-1]:Integer}:{}
; REINTMIX-NEXT: double %x: {[-1]:Float@double}
; REINTMIX-NEXT: i1 %c: {[-1]:Integer}
; REINTMIX-NEXT: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; REINTMIX-NEXT: i64 %k: {[-1]:Integer}
; REINTMIX:   %loaded = load i64, ptr %p, align 8: {[-1]:Float@double}
; REINTMIX:   %shifted = shl nuw nsw i64 1, %k: {[-1]:Anything}
; REINTMIX:   %phi = phi i64 [ %loaded, %bb1 ], [ %shifted, %bb2 ]: {[-1]:Float@double}
; REINTMIX-NEXT:   %bc = bitcast i64 %phi to double: {[-1]:Float@double}

define double @reinterpret_or_arg(double %x, i64 %k) {
entry:
  %o = or i64 %k, 4607182418800017408
  %bc = bitcast i64 %o to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTOR: reinterpret_or_arg - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{}
; REINTOR-NEXT: double %x: {[-1]:Float@double}
; REINTOR-NEXT: i64 %k: {[-1]:Integer}
; REINTOR-NEXT: entry
; REINTOR-NEXT:   %o = or i64 %k, 4607182418800017408: {[-1]:Anything}
; REINTOR-NEXT:   %bc = bitcast i64 %o to double: {[-1]:Anything}
; REINTOR-NEXT:   %r = fmul double %x, %bc: {[-1]:Float@double}

define double @reinterpret_xor_arg(double %x, i64 %k) {
entry:
  %o = xor i64 %k, -9223372036854775808
  %bc = bitcast i64 %o to double
  %r = fmul double %x, %bc
  ret double %r
}

; REINTXOR: reinterpret_xor_arg - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Integer}:{}
; REINTXOR-NEXT: double %x: {[-1]:Float@double}
; REINTXOR-NEXT: i64 %k: {[-1]:Integer}
; REINTXOR-NEXT: entry
; REINTXOR-NEXT:   %o = xor i64 %k, -9223372036854775808: {[-1]:Anything}
; REINTXOR-NEXT:   %bc = bitcast i64 %o to double: {[-1]:Anything}
; REINTXOR-NEXT:   %r = fmul double %x, %bc: {[-1]:Float@double}
