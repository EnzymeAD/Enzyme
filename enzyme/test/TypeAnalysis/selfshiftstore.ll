; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=pos_shift_concrete -o /dev/null | FileCheck %s --check-prefix=POS_CONCRETE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=pos_shift_concrete -S -o /dev/null | FileCheck %s --check-prefix=POS_CONCRETE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=pos_shift_homogeneous -o /dev/null | FileCheck %s --check-prefix=POS_HOMOG; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=pos_shift_homogeneous -S -o /dev/null | FileCheck %s --check-prefix=POS_HOMOG
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=neg_shift_concrete -o /dev/null | FileCheck %s --check-prefix=NEG_CONCRETE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=neg_shift_concrete -S -o /dev/null | FileCheck %s --check-prefix=NEG_CONCRETE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=neg_shift_homogeneous -o /dev/null | FileCheck %s --check-prefix=NEG_HOMOG; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=neg_shift_homogeneous -S -o /dev/null | FileCheck %s --check-prefix=NEG_HOMOG
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=pos_shift_separate_geps -o /dev/null | FileCheck %s --check-prefix=SEP_GEPS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=pos_shift_separate_geps -S -o /dev/null | FileCheck %s --check-prefix=SEP_GEPS
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=diff_slots -o /dev/null | FileCheck %s --check-prefix=DIFF_SLOTS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=diff_slots -S -o /dev/null | FileCheck %s --check-prefix=DIFF_SLOTS
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gvn_forwarded_neg_shift -o /dev/null | FileCheck %s --check-prefix=GVN_NEG; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gvn_forwarded_neg_shift -S -o /dev/null | FileCheck %s --check-prefix=GVN_NEG
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gvn_forwarded_pos_shift -o /dev/null | FileCheck %s --check-prefix=GVN_POS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gvn_forwarded_pos_shift -S -o /dev/null | FileCheck %s --check-prefix=GVN_POS
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=phi_pos_shift -o /dev/null | FileCheck %s --check-prefix=PHI_POS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=phi_pos_shift -S -o /dev/null | FileCheck %s --check-prefix=PHI_POS

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

declare ptr @make_slot()
declare void @use_ptr(ptr)

; Positive self-shifting store (`*slot = *slot + 8`, e.g. popfirst!/_deletebeg!)
; must not clone concrete pointee offsets across every multiple of 8 up to
; MaxTypeOffset.
define void @pos_shift_concrete() {
entry:
  %slot = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Pointer, [-1,0,0,8]:Integer}" ptr @make_slot()
  %p = load ptr, ptr %slot, align 8
  %np = getelementptr i8, ptr %p, i64 8
  store ptr %np, ptr %slot, align 8
  ret void
}

; POS_CONCRETE: pos_shift_concrete - {} |
; POS_CONCRETE: %slot = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Pointer, [-1,0,0,8]:Integer}{{$}}
; POS_CONCRETE-NEXT: %p = load ptr, ptr %slot, align 8: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,8]:Integer}{{$}}
; POS_CONCRETE-NEXT: %np = getelementptr i8, ptr %p, i64 8: {[-1]:Pointer}{{$}}

; Shift-invariant (`-1`) pointee types are preserved across a positive
; self-shifting store.
define void @pos_shift_homogeneous() {
entry:
  %slot = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}" ptr @make_slot()
  %p = load ptr, ptr %slot, align 8
  %np = getelementptr i8, ptr %p, i64 8
  store ptr %np, ptr %slot, align 8
  ret void
}

; POS_HOMOG: pos_shift_homogeneous - {} |
; POS_HOMOG: %slot = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}
; POS_HOMOG-NEXT: %p = load ptr, ptr %slot, align 8: {[-1]:Pointer, [-1,-1]:Float@double}
; POS_HOMOG-NEXT: %np = getelementptr i8, ptr %p, i64 8: {[-1]:Pointer, [-1,-1]:Float@double}

; Negative self-shifting store (`*slot = *slot - 16`, e.g. pushfirst!/_growbeg!)
; must not clone concrete pointee offsets upward through the DOWN->store cycle.
define void @neg_shift_concrete() {
entry:
  %slot = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double, [-1,0,8]:Integer}" ptr @make_slot()
  %p = load ptr, ptr %slot, align 8
  %np = getelementptr i8, ptr %p, i64 -16
  store ptr %np, ptr %slot, align 8
  ret void
}

; NEG_CONCRETE: neg_shift_concrete - {} |
; NEG_CONCRETE: %slot = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double, [-1,0,8]:Integer}{{$}}
; NEG_CONCRETE-NEXT: %p = load ptr, ptr %slot, align 8: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer}{{$}}
; NEG_CONCRETE-NEXT: %np = getelementptr i8, ptr %p, i64 -16: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,16]:Float@double, [-1,24]:Integer}{{$}}

; Shift-invariant (`-1`) pointee types propagate from value to slot across a
; negative self-shifting store.
define void @neg_shift_homogeneous(ptr %slot) {
entry:
  %p = load ptr, ptr %slot, align 8
  %np = getelementptr i8, ptr %p, i64 -8
  call void @use_ptr(ptr "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %np)
  store ptr %np, ptr %slot, align 8
  ret void
}

; NEG_HOMOG: neg_shift_homogeneous - {} |{[-1]:Pointer}:{}
; NEG_HOMOG: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}
; NEG_HOMOG: %p = load ptr, ptr %slot, align 8: {[-1]:Pointer, [-1,-1]:Float@double}
; NEG_HOMOG-NEXT: %np = getelementptr i8, ptr %p, i64 -8: {[-1]:Pointer, [-1,-1]:Float@double}

; Two distinct GEP instructions targeting the same constant offset from the
; same base object are recognized as the same slot.
define void @pos_shift_separate_geps() {
entry:
  %obj = call "enzyme_type"="{[-1]:Pointer, [-1,16]:Pointer, [-1,16,0]:Pointer, [-1,16,0,0]:Integer}" ptr @make_slot()
  %slot1 = getelementptr i8, ptr %obj, i64 16
  %p = load ptr, ptr %slot1, align 8
  %np = getelementptr i8, ptr %p, i64 8
  %slot2 = getelementptr i8, ptr %obj, i64 16
  store ptr %np, ptr %slot2, align 8
  ret void
}

; SEP_GEPS: pos_shift_separate_geps - {} |
; SEP_GEPS: %obj = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,16]:Pointer, [-1,16,0]:Pointer, [-1,16,0,0]:Integer}{{$}}
; SEP_GEPS: %np = getelementptr i8, ptr %p, i64 8: {[-1]:Pointer}{{$}}

; Storing to a different constant offset in the same object is NOT a
; self-shifting store, so concrete pointee types propagate normally.
define void @diff_slots() {
entry:
  %obj = call "enzyme_type"="{[-1]:Pointer, [-1,8]:Pointer, [-1,16]:Pointer, [-1,16,0]:Float@double}" ptr @make_slot()
  %slot1 = getelementptr i8, ptr %obj, i64 8
  %p = load ptr, ptr %slot1, align 8
  %np = getelementptr i8, ptr %p, i64 8
  %slot2 = getelementptr i8, ptr %obj, i64 16
  store ptr %np, ptr %slot2, align 8
  ret void
}

; DIFF_SLOTS: diff_slots - {} |
; DIFF_SLOTS: %obj = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,8]:Pointer, [-1,8,8]:Float@double, [-1,16]:Pointer, [-1,16,0]:Float@double}{{$}}
; DIFF_SLOTS-NEXT: %slot1 = getelementptr i8, ptr %obj, i64 8: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,8]:Float@double, [-1,8]:Pointer, [-1,8,0]:Float@double}{{$}}
; DIFF_SLOTS-NEXT: %p = load ptr, ptr %slot1, align 8: {[-1]:Pointer, [-1,8]:Float@double}{{$}}
; DIFF_SLOTS-NEXT: %np = getelementptr i8, ptr %p, i64 8: {[-1]:Pointer, [-1,0]:Float@double}{{$}}

; GVN store-to-load forwarding replaces `load %slot` with a previously stored
; pointer `%base`, producing `store %base, %slot; %np = gep %base, -16; store %np, %slot`.
define void @gvn_forwarded_neg_shift(ptr %slot) {
entry:
  %base = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer}" ptr @make_slot()
  store ptr %base, ptr %slot, align 8
  %np = getelementptr i8, ptr %base, i64 -16
  store ptr %np, ptr %slot, align 8
  ret void
}

; GVN_NEG: gvn_forwarded_neg_shift - {} |{[-1]:Pointer}:{}
; GVN_NEG: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double, [-1,0,8]:Integer}{{$}}
; GVN_NEG: %base = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer}{{$}}
; GVN_NEG: %np = getelementptr i8, ptr %base, i64 -16: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,16]:Float@double, [-1,24]:Integer}{{$}}

; GVN-forwarded positive shift (`store %base, %slot; %np = gep %base, +8; store %np, %slot`).
define void @gvn_forwarded_pos_shift(ptr %slot) {
entry:
  %base = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Integer}" ptr @make_slot()
  store ptr %base, ptr %slot, align 8
  %np = getelementptr i8, ptr %base, i64 8
  store ptr %np, ptr %slot, align 8
  ret void
}

; GVN_POS: gvn_forwarded_pos_shift - {} |{[-1]:Pointer}:{}
; GVN_POS: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Integer}{{$}}
; GVN_POS: %base = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Integer}{{$}}
; GVN_POS: %np = getelementptr i8, ptr %base, i64 8: {[-1]:Pointer}{{$}}

; Positive self-shifting store through a non-loop diamond PHI merging a load
; from `%slot` (as produced by inlined `pushfirst!` followed by `popfirst!`).
define void @phi_pos_shift(i1 %cond, ptr %other) {
entry:
  %slot = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Integer}" ptr @make_slot()
  br i1 %cond, label %load_bb, label %merge

load_bb:
  %p_ld = load ptr, ptr %slot, align 8
  br label %merge

merge:
  %p = phi ptr [ %other, %entry ], [ %p_ld, %load_bb ]
  %np = getelementptr i8, ptr %p, i64 8
  store ptr %np, ptr %slot, align 8
  ret void
}

; PHI_POS: phi_pos_shift - {} |
; PHI_POS: %slot = call {{.*}} ptr @make_slot(): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Integer}{{$}}
; PHI_POS: %np = getelementptr i8, ptr %p, i64 8: {[-1]:Pointer}{{$}}
