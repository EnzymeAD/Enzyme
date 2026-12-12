; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(instsimplify,adce)" -enzyme-preopt=false -S | FileCheck %s; fi

declare double @__enzyme_fwddiff(...)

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

define double @d_exp2_k(double %x, double %dx, i64 %k) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @exp2_k, metadata !"enzyme_dup", double %x, double %dx, metadata !"enzyme_const", i64 %k)
  ret double %r
}

; CHECK: define internal double @fwddiffeexp2_k(double %x, double %"x'", i64 %k)
; CHECK: L15:
; CHECK-NEXT:   %value_phi = phi double [ %bitcast_coercion, %L6 ], [ %bitcast_coercion1, %L11 ], [ {{(\+inf|0x7FF0000000000000)}}, %top ]
; CHECK-NEXT:   %[[d:.+]] = fmul fast double %"x'", %value_phi
; CHECK-NEXT:   ret double %[[d]]
