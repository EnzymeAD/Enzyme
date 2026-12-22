; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=inp -S -o /dev/null | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=inp -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=UNSTABLE

@ptr = private unnamed_addr global i64 zeroinitializer, align 1
@ptr2 = private unnamed_addr global i64 zeroinitializer, align 1

define double @inp(<2 x double> %v, <2 x double> %w, <2 x i1> %cv, <4 x i1> %ch, i1 %c) {
entry:
  %maskv = sext <2 x i1> %cv to <2 x i64>
  %notv = xor <2 x i64> %maskv, <i64 -1, i64 -1>
  %cstv = bitcast <2 x double> %v to <2 x i64>
  %cstw = bitcast <2 x double> %w to <2 x i64>
  ; A select between floats
  %andv = and <2 x i64> %cstv, %maskv
  %andw = and <2 x i64> %cstw, %notv
  %selv = or <2 x i64> %andw, %andv
  ; A select between a float and zero
  %and0 = and <2 x i64> zeroinitializer, %notv
  %sel0 = or <2 x i64> %and0, %andv
  %res0 = bitcast <2 x i64> %sel0 to <2 x double>
  ; A mask of halves of floats
  %maskh = sext <4 x i1> %ch to <4 x i32>
  %csth = bitcast <2 x double> %v to <4 x i32>
  %andh = and <4 x i32> %csth, %maskh
  ; A masked value and a select that are only used as floats
  %mask = sext i1 %c to i64
  %not = xor i64 %mask, -1
  %i = load i64, ptr @ptr, align 4
  %j = load i64, ptr @ptr2, align 4
  %andi = and i64 %i, %mask
  %andj = and i64 %j, %not
  %sel = or i64 %andi, %andj
  %resi = bitcast i64 %andi to double
  %res = bitcast i64 %sel to double
  %add = fadd double %resi, %res
  ret double %add
}

; CHECK: inp - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Float@double}:{} {[-1]:Integer}:{} {[-1]:Integer}:{} {[-1]:Integer}:{}
; CHECK-NEXT: <2 x double> %v: {[-1]:Float@double}
; CHECK-NEXT: <2 x double> %w: {[-1]:Float@double}
; CHECK-NEXT: <2 x i1> %cv: {[-1]:Integer}
; CHECK-NEXT: <4 x i1> %ch: {[-1]:Integer}
; CHECK-NEXT: i1 %c: {[-1]:Integer}
; CHECK-NEXT: entry
; CHECK-NEXT:   %maskv = sext <2 x i1> %cv to <2 x i64>: {[-1]:Integer}
; CHECK-NEXT:   %notv = xor <2 x i64> %maskv, <i64 -1, i64 -1>: {[-1]:Anything}
; CHECK-NEXT:   %cstv = bitcast <2 x double> %v to <2 x i64>: {[-1]:Float@double}
; CHECK-NEXT:   %cstw = bitcast <2 x double> %w to <2 x i64>: {[-1]:Float@double}
; CHECK-NEXT:   %andv = and <2 x i64> %cstv, %maskv: {[-1]:Float@double}
; CHECK-NEXT:   %andw = and <2 x i64> %cstw, %notv: {[-1]:Float@double}
; CHECK-NEXT:   %selv = or <2 x i64> %andw, %andv: {[-1]:Float@double}
; CHECK-NEXT:   %and0 = and <2 x i64> zeroinitializer, %notv: {[-1]:Anything}
; CHECK-NEXT:   %sel0 = or <2 x i64> %and0, %andv: {[-1]:Float@double}
; CHECK-NEXT:   %res0 = bitcast <2 x i64> %sel0 to <2 x double>: {[-1]:Float@double}
; CHECK-NEXT:   %maskh = sext <4 x i1> %ch to <4 x i32>: {[-1]:Integer}
; CHECK-NEXT:   %csth = bitcast <2 x double> %v to <4 x i32>: {[-1]:Float@double}
; CHECK-NEXT:   %andh = and <4 x i32> %csth, %maskh: {}
; CHECK-NEXT:   %mask = sext i1 %c to i64: {[-1]:Integer}
; CHECK-NEXT:   %not = xor i64 %mask, -1: {[-1]:Anything}
; CHECK-NEXT:   %i = load i64, ptr @ptr, align 4: {[-1]:Float@double}
; CHECK-NEXT:   %j = load i64, ptr @ptr2, align 4: {[-1]:Float@double}
; CHECK-NEXT:   %andi = and i64 %i, %mask: {[-1]:Float@double}
; CHECK-NEXT:   %andj = and i64 %j, %not: {[-1]:Float@double}
; CHECK-NEXT:   %sel = or i64 %andi, %andj: {[-1]:Float@double}
; CHECK-NEXT:   %resi = bitcast i64 %andi to double: {[-1]:Float@double}
; CHECK-NEXT:   %res = bitcast i64 %sel to double: {[-1]:Float@double}
; CHECK-NEXT:   %add = fadd double %resi, %res: {[-1]:Float@double}
; CHECK-NEXT:   ret double %add: {}

; Like the operands of a select, what is masked or selected is not known to be
; a float from its use as one if types are not stable.
; UNSTABLE:   %i = load i64, ptr @ptr, align 4: {}
; UNSTABLE-NEXT:   %j = load i64, ptr @ptr2, align 4: {}
; UNSTABLE-NEXT:   %andi = and i64 %i, %mask: {[-1]:Float@double}
; UNSTABLE-NEXT:   %andj = and i64 %j, %not: {}
; UNSTABLE-NEXT:   %sel = or i64 %andi, %andj: {[-1]:Float@double}
