; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=het_loop -o /dev/null | FileCheck %s --check-prefix=SCALAR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=het_loop -S -o /dev/null | FileCheck %s --check-prefix=SCALAR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=struct_loop -o /dev/null | FileCheck %s --check-prefix=STRUCT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=struct_loop -S -o /dev/null | FileCheck %s --check-prefix=STRUCT
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=ptr_bump -o /dev/null | FileCheck %s --check-prefix=PTR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ptr_bump -S -o /dev/null | FileCheck %s --check-prefix=PTR

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

declare i32 @get_idx(ptr)
declare noalias nonnull ptr @alloc_f64()
declare void @consume(ptr)

; Depth-1 scalar type ({[-1]:Float@double}) from a loop-header PHI propagates
; across the backedge to type the latch dynamic-GEP load, matching the entry edge.
define void @het_loop(ptr nocapture readonly %p, ptr %syms, i64 %n, i1 %guard) {
entry:
  %sym0 = load ptr, ptr %syms, align 8
  %idx0 = call i32 @get_idx(ptr %sym0)
  %i0 = zext i32 %idx0 to i64
  %gep0 = getelementptr inbounds { [2 x double], [2 x ptr] }, ptr %p, i64 0, i32 0, i64 %i0
  br i1 %guard, label %guard_exit0, label %guard_pass0

guard_pass0:
  %ld0 = load double, ptr %gep0, align 8
  br label %guard_exit0

guard_exit0:
  %v0 = phi double [ undef, %entry ], [ %ld0, %guard_pass0 ]
  br label %loop

loop:
  %iv = phi i64 [ 0, %guard_exit0 ], [ %iv.next, %latch ]
  %val = phi double [ %v0, %guard_exit0 ], [ %v_next, %latch ]
  %box = call ptr @alloc_f64(), !enzyme_type !0
  store double %val, ptr %box, align 8
  call void @consume(ptr %box)
  %iv.next = add i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %next

next:
  %symp = getelementptr inbounds ptr, ptr %syms, i64 %iv.next
  %symi = load ptr, ptr %symp, align 8
  %idx1 = call i32 @get_idx(ptr %symi)
  %i1 = zext i32 %idx1 to i64
  %gep1 = getelementptr inbounds { [2 x double], [2 x ptr] }, ptr %p, i64 0, i32 0, i64 %i1
  br i1 %guard, label %latch, label %guard_pass1

guard_pass1:
  %ld1 = load double, ptr %gep1, align 8
  br label %latch

latch:
  %v_next = phi double [ undef, %next ], [ %ld1, %guard_pass1 ]
  br label %loop

exit:
  ret void
}

; SCALAR: {{^}}guard_pass0
; SCALAR-NEXT:   %ld0 = load double, ptr %gep0, align 8: {[-1]:Float@double}
; SCALAR: {{^}}loop
; SCALAR:   %val = phi double [ %v0, %guard_exit0 ], [ %v_next, %latch ]: {[-1]:Float@double}
; SCALAR: {{^}}next
; SCALAR:   %gep1 = getelementptr inbounds { [2 x double], [2 x ptr] }, ptr %p, i64 0, i32 0, i64 %i1: {[-1]:Pointer, [-1,0]:Float@double}
; SCALAR: {{^}}guard_pass1
; SCALAR-NEXT:   %ld1 = load double, ptr %gep1, align 8: {[-1]:Float@double}
; SCALAR: {{^}}latch
; SCALAR-NEXT:   %v_next = phi double [ undef, %next ], [ %ld1, %guard_pass1 ]: {[-1]:Float@double}

; Depth-1 aggregate layout ({[0]:Float@double, [8]:Integer}) also propagates
; across the loop-header backedge.
define void @struct_loop(ptr %p, ptr %out, i64 %n) {
entry:
  %init = load { double, i64 }, ptr %p, align 8
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %cur = phi { double, i64 } [ %init, %entry ], [ %ld, %loop ]
  %a = extractvalue { double, i64 } %cur, 0
  %b = extractvalue { double, i64 } %cur, 1
  %fa = fadd double %a, 1.0
  %cmpb = icmp ugt i64 %b, 10
  %ib = zext i1 %cmpb to i64
  %s1 = insertvalue { double, i64 } undef, double %fa, 0
  %s2 = insertvalue { double, i64 } %s1, i64 %ib, 1
  store { double, i64 } %s2, ptr %out, align 8
  %idx = call i32 @get_idx(ptr %p)
  %ext = zext i32 %idx to i64
  %gep = getelementptr inbounds { double, i64 }, ptr %p, i64 %ext
  %ld = load { double, i64 }, ptr %gep, align 8
  %iv.next = add i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; STRUCT: {{^}}loop
; STRUCT:   %cur = phi { double, i64 } [ %init, %entry ], [ %ld, %loop ]: {[0]:Float@double, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer}
; STRUCT:   %gep = getelementptr inbounds { double, i64 }, ptr %p, i64 %ext: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer}
; STRUCT-NEXT:   %ld = load { double, i64 }, ptr %gep, align 8: {[0]:Float@double, [8]:Integer, [9]:Integer, [10]:Integer, [11]:Integer, [12]:Integer, [13]:Integer, [14]:Integer, [15]:Integer}

; Pointer-pointee entries (depth >= 2, e.g. [-1,0]) must NOT propagate across
; the backedge, preventing infinite offset growth on bumped pointers.
define void @ptr_bump(ptr %p, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %ptr = phi ptr [ %p, %entry ], [ %np, %loop ]
  %np = getelementptr i64, ptr %ptr, i64 1
  %ld = load double, ptr %ptr, align 8
  %f = fadd double %ld, 1.0
  store double %f, ptr %ptr, align 8
  %iv.next = add nuw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; PTR: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; PTR: loop
; PTR:   %ptr = phi ptr [ %p, %entry ], [ %np, %loop ]: {[-1]:Pointer, [-1,0]:Float@double}
; PTR-NEXT:   %np = getelementptr i64, ptr %ptr, i64 1: {[-1]:Pointer}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}
