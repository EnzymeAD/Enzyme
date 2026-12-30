; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=guarded_range -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=GUARDED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=guarded_range -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=GUARDED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=unguarded_range -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=UNGUARDED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=unguarded_range -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=UNGUARDED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=ult_in_range -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=ULT_OK; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ult_in_range -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=ULT_OK
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=ult_out_of_range -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=ULT_OOR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ult_out_of_range -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=ULT_OOR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=mixed_struct -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=MIXED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=mixed_struct -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=MIXED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=partial_unknown -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=PARTIAL; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=partial_unknown -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=PARTIAL
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=merged_phi_range -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=MERGED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=merged_phi_range -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=MERGED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=byte_gep_scaled -enzyme-strict-aliasing=0 -o /dev/null | FileCheck %s --check-prefix=SCALED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=byte_gep_scaled -enzyme-strict-aliasing=0 -S -o /dev/null | FileCheck %s --check-prefix=SCALED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=no_up_pollution -o /dev/null | FileCheck %s --check-prefix=NOUP; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=no_up_pollution -S -o /dev/null | FileCheck %s --check-prefix=NOUP

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

declare i32 @field_index(ptr, ptr, i32)
declare ptr @get_obj()
declare void @sink_f(double)
declare void @sink_i(i64)

; (1) !range [-1, 4) + dominating `icmp eq -1` guard -> [0, 4) in { [4 x double], [4 x ptr] }
define void @guarded_range(ptr %sym) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !10
  %idx = call i32 @field_index(ptr null, ptr %sym, i32 0), !range !0
  %bad = icmp eq i32 %idx, -1
  br i1 %bad, label %err, label %ok
err:
  ret void
ok:
  %ext = zext i32 %idx to i64
  %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %ext
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; GUARDED: {{^}}ok
; GUARDED:   %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %ext: {[-1]:Pointer, [-1,0]:Float@double}
; GUARDED-NEXT:   %v = load double, ptr %gep, align 8: {[-1]:Float@double}

; (2) Unguarded !range [-1, 4): -1 is still possible -> must remain untyped
define void @unguarded_range(ptr %sym) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !10
  %idx = call i32 @field_index(ptr null, ptr %sym, i32 0), !range !0
  %ext = sext i32 %idx to i64
  %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %ext
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; UNGUARDED:   %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %ext: {[-1]:Pointer}
; UNGUARDED-NEXT:   %v = load double, ptr %gep, align 8: {}

; (3) Dominating `icmp ult %idx, 4` -> [0, 4) -> Float@double
define void @ult_in_range(i64 %idx) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !10
  %okc = icmp ult i64 %idx, 4
  br i1 %okc, label %ok, label %err
err:
  ret void
ok:
  %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %idx
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; ULT_OK: {{^}}ok
; ULT_OK-NEXT:   %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %idx: {[-1]:Pointer, [-1,0]:Float@double}
; ULT_OK-NEXT:   %v = load double, ptr %gep, align 8: {[-1]:Float@double}

; (4) `icmp ult %idx, 5` overflows into ptr at byte 32 -> Float@double & Pointer = {}
define void @ult_out_of_range(i64 %idx) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !10
  %okc = icmp ult i64 %idx, 5
  br i1 %okc, label %ok, label %err
err:
  ret void
ok:
  %gep = getelementptr inbounds double, ptr %p, i64 %idx
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; ULT_OOR: {{^}}ok
; ULT_OOR-NEXT:   %gep = getelementptr inbounds double, ptr %p, i64 %idx: {[-1]:Pointer}
; ULT_OOR-NEXT:   %v = load double, ptr %gep, align 8: {}

; (5) Mixed { double, i64 } with `icmp ult %idx, 2` -> Float@double & Integer = {}
define void @mixed_struct(i64 %idx) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !20
  %okc = icmp ult i64 %idx, 2
  br i1 %okc, label %ok, label %err
err:
  ret void
ok:
  %gep = getelementptr inbounds i64, ptr %p, i64 %idx
  %v = load i64, ptr %gep, align 8
  call void @sink_i(i64 %v)
  ret void
}

; MIXED: {{^}}ok
; MIXED-NEXT:   %gep = getelementptr inbounds i64, ptr %p, i64 %idx: {[-1]:Pointer}
; MIXED-NEXT:   %v = load i64, ptr %gep, align 8: {}

; (6) Missing/unknown slot at offset 24 inside [0, 4) -> must drop to {}
define void @partial_unknown(i64 %idx) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !30
  %okc = icmp ult i64 %idx, 4
  br i1 %okc, label %ok, label %err
err:
  ret void
ok:
  %gep = getelementptr inbounds double, ptr %p, i64 %idx
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; PARTIAL: {{^}}ok
; PARTIAL-NEXT:   %gep = getelementptr inbounds double, ptr %p, i64 %idx: {[-1]:Pointer}
; PARTIAL-NEXT:   %v = load double, ptr %gep, align 8: {}

; (7) Merged PHI of two guarded range-bounded indices
define void @merged_phi_range(i1 %cond, ptr %s0, ptr %s1) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !10
  br i1 %cond, label %b0, label %b1
b0:
  %idx0 = call i32 @field_index(ptr null, ptr %s0, i32 0), !range !0
  %bad0 = icmp eq i32 %idx0, -1
  br i1 %bad0, label %err, label %merge
b1:
  %idx1 = call i32 @field_index(ptr null, ptr %s1, i32 0), !range !0
  %bad1 = icmp eq i32 %idx1, -1
  br i1 %bad1, label %err, label %merge
err:
  ret void
merge:
  %phi = phi i32 [ %idx0, %b0 ], [ %idx1, %b1 ]
  %ext = zext i32 %phi to i64
  %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %ext
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; MERGED: {{^}}merge
; MERGED:   %gep = getelementptr inbounds { [4 x double], [4 x ptr] }, ptr %p, i64 0, i32 0, i64 %ext: {[-1]:Pointer, [-1,0]:Float@double}
; MERGED-NEXT:   %v = load double, ptr %gep, align 8: {[-1]:Float@double}

; (8) Flattened byte GEP with stride + inner offset: add (shl %ext, 4), 16
;     targeting .im of [2 x { double, double }] after an i64 header
define void @byte_gep_scaled(ptr %sym) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !40
  %idx = call i32 @field_index(ptr null, ptr %sym, i32 0), !range !1
  %bad = icmp eq i32 %idx, -1
  br i1 %bad, label %err, label %ok
err:
  ret void
ok:
  %ext = zext i32 %idx to i64
  %sh = shl nuw nsw i64 %ext, 4
  %off = add nuw nsw i64 %sh, 16
  %gep = getelementptr inbounds i8, ptr %p, i64 %off
  %v = load double, ptr %gep, align 8
  call void @sink_f(double %v)
  ret void
}

; SCALED: {{^}}ok
; SCALED:   %gep = getelementptr inbounds i8, ptr %p, i64 %off: {[-1]:Pointer, [-1,0]:Float@double}
; SCALED-NEXT:   %v = load double, ptr %gep, align 8: {[-1]:Float@double}

; (9) Range bound must NEVER propagate UP to the base pointer
define void @no_up_pollution(i64 %idx, double %x) {
entry:
  %p = call ptr @get_obj(), !enzyme_type !50
  %okc = icmp ult i64 %idx, 4
  br i1 %okc, label %ok, label %err
ok:
  %gep = getelementptr inbounds double, ptr %p, i64 %idx
  %add = fadd double %x, 1.0
  store double %add, ptr %gep, align 8
  br label %err
err:
  ret void
}

; NOUP: {{^}}entry
; NOUP-NEXT:   %p = call ptr @get_obj(), !enzyme_type !{{[0-9]+}}: {[-1]:Pointer}

!0 = !{i32 -1, i32 4}
!1 = !{i32 -1, i32 2}

!10 = !{!"Unknown", i32 -1, !11}
!11 = !{!"Pointer", i32 0, !12, i32 8, !12, i32 16, !12, i32 24, !12, i32 32, !13, i32 40, !13, i32 48, !13, i32 56, !13}
!12 = !{!"Float@double"}
!13 = !{!"Pointer"}

!20 = !{!"Unknown", i32 -1, !21}
!21 = !{!"Pointer", i32 0, !12, i32 8, !22}
!22 = !{!"Integer"}

!30 = !{!"Unknown", i32 -1, !31}
!31 = !{!"Pointer", i32 0, !12, i32 8, !12, i32 16, !12}

!40 = !{!"Unknown", i32 -1, !41}
!41 = !{!"Pointer", i32 0, !22, i32 8, !12, i32 16, !12, i32 24, !12, i32 32, !12}

!50 = !{!"Unknown", i32 -1, !13}
