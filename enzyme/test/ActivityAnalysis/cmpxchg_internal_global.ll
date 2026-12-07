; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=thread_id_cas -o /dev/null | FileCheck %s --check-prefix=TID; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=thread_id_cas -S -o /dev/null | FileCheck %s --check-prefix=TID
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=thread_id_cas_late_slot -o /dev/null | FileCheck %s --check-prefix=LATE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=thread_id_cas_late_slot -S -o /dev/null | FileCheck %s --check-prefix=LATE
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=thread_id_cas_tls_intrinsic -S -o /dev/null | FileCheck %s --check-prefix=TLS; fi
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=active_float_internal_cas -o /dev/null | FileCheck %s --check-prefix=ACTIVE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=active_float_internal_cas -S -o /dev/null | FileCheck %s --check-prefix=ACTIVE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=shared_counter_cas -o /dev/null | FileCheck %s --check-prefix=SHARED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=shared_counter_cas -S -o /dev/null | FileCheck %s --check-prefix=SHARED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=escaped_slot_cas -o /dev/null | FileCheck %s --check-prefix=ESCAPED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=escaped_slot_cas -S -o /dev/null | FileCheck %s --check-prefix=ESCAPED

@counter = internal global i64 1, align 8
@tls_id = internal thread_local global i64 0, align 8
@counter_late = internal global i64 1, align 8
@tls_id_late = internal thread_local global i64 0, align 8
@counter_tls = internal global i64 1, align 8
@tls_intrinsic = internal thread_local global i64 0, align 8
@float_state = internal global i64 0, align 8
@shared_counter = internal global i64 1, align 8
@counter_escaped = internal global i64 1, align 8
@tls_escaped = internal thread_local global i64 0, align 8

declare ptr @llvm.threadlocal.address.p0(ptr)
declare void @sink(ptr)

; Internal integer counter CAS whose result is stored only into an inactive TLS slot.
define void @thread_id_cas(ptr %arg) {
entry:
  %cur = load i64, ptr @tls_id, align 8
  %empty = icmp eq i64 %cur, 0
  br i1 %empty, label %alloc_id, label %done

alloc_id:
  %init = load atomic i64, ptr @counter monotonic, align 8
  br label %cas_loop

cas_loop:
  %old = phi i64 [ %init, %alloc_id ], [ %prev, %cas_loop ]
  %next = add nuw i64 %old, 1
  %cx = cmpxchg weak ptr @counter, i64 %old, i64 %next monotonic monotonic, align 8
  %prev = extractvalue { i64, i1 } %cx, 0
  %ok = extractvalue { i64, i1 } %cx, 1
  br i1 %ok, label %got_id, label %cas_loop

got_id:
  store i64 %next, ptr @tls_id, align 8
  br label %done

done:
  call void @sink(ptr %arg)
  ret void
}

; Same pattern when the internal slot is only accessed after the CAS loop.
define void @thread_id_cas_late_slot(ptr %arg) {
entry:
  %init = load atomic i64, ptr @counter_late monotonic, align 8
  br label %cas_loop

cas_loop:
  %old = phi i64 [ %init, %entry ], [ %prev, %cas_loop ]
  %next = add nuw i64 %old, 1
  %cx = cmpxchg weak ptr @counter_late, i64 %old, i64 %next monotonic monotonic, align 8
  %prev = extractvalue { i64, i1 } %cx, 0
  %ok = extractvalue { i64, i1 } %cx, 1
  br i1 %ok, label %got_id, label %cas_loop

got_id:
  store i64 %next, ptr @tls_id_late, align 8
  %check = load i64, ptr @tls_id_late, align 8
  %nz = icmp ne i64 %check, 0
  br i1 %nz, label %done, label %done

done:
  call void @sink(ptr %arg)
  ret void
}

; Same pattern through llvm.threadlocal.address (LLVM 16+).
define void @thread_id_cas_tls_intrinsic(ptr %arg) {
entry:
  %tls = call ptr @llvm.threadlocal.address.p0(ptr @tls_intrinsic)
  %cur = load i64, ptr %tls, align 8
  %empty = icmp eq i64 %cur, 0
  br i1 %empty, label %alloc_id, label %done

alloc_id:
  %init = load atomic i64, ptr @counter_tls monotonic, align 8
  br label %cas_loop

cas_loop:
  %old = phi i64 [ %init, %alloc_id ], [ %prev, %cas_loop ]
  %next = add nuw i64 %old, 1
  %cx = cmpxchg weak ptr @counter_tls, i64 %old, i64 %next monotonic monotonic, align 8
  %prev = extractvalue { i64, i1 } %cx, 0
  %ok = extractvalue { i64, i1 } %cx, 1
  br i1 %ok, label %got_id, label %cas_loop

got_id:
  store i64 %next, ptr %tls, align 8
  br label %done

done:
  call void @sink(ptr %arg)
  ret void
}

; Soundness check: an internal global carrying bitcast active floats through cmpxchg
; must remain active.
define double @active_float_internal_cas(double %x) {
entry:
  %init = load atomic i64, ptr @float_state monotonic, align 8
  br label %cas_loop

cas_loop:
  %old = phi i64 [ %init, %entry ], [ %prev, %cas_loop ]
  %old_f = bitcast i64 %old to double
  %next_f = fadd double %old_f, %x
  %next = bitcast double %next_f to i64
  %cx = cmpxchg ptr @float_state, i64 %old, i64 %next acq_rel acquire, align 8
  %prev = extractvalue { i64, i1 } %cx, 0
  %ok = extractvalue { i64, i1 } %cx, 1
  br i1 %ok, label %done, label %cas_loop

done:
  %out_bits = load atomic i64, ptr @float_state monotonic, align 8
  %out_f = bitcast i64 %out_bits to double
  ret double %out_f
}

; Soundness check: an internal global also accessed by another function must
; stay conservatively active.
define void @other_fn() {
entry:
  %v = load atomic i64, ptr @shared_counter monotonic, align 8
  %n = add i64 %v, 1
  %cx = cmpxchg ptr @shared_counter, i64 %v, i64 %n monotonic monotonic, align 8
  ret void
}

define void @shared_counter_cas(ptr %arg) {
entry:
  %init = load atomic i64, ptr @shared_counter monotonic, align 8
  %next = add nuw i64 %init, 1
  %cx = cmpxchg weak ptr @shared_counter, i64 %init, i64 %next monotonic monotonic, align 8
  call void @sink(ptr %arg)
  ret void
}

; Soundness check: storing the CAS result into an internal slot read by
; another function must keep the counter conservatively active.
define i64 @read_escaped_slot() {
entry:
  %v = load i64, ptr @tls_escaped, align 8
  ret i64 %v
}

define void @escaped_slot_cas(ptr %arg) {
entry:
  %init = load atomic i64, ptr @counter_escaped monotonic, align 8
  %next = add nuw i64 %init, 1
  %cx = cmpxchg weak ptr @counter_escaped, i64 %init, i64 %next monotonic monotonic, align 8
  store i64 %next, ptr @tls_escaped, align 8
  call void @sink(ptr %arg)
  ret void
}

; TID: ptr %arg: icv:0
; TID: {{^alloc_id$}}
; TID-NEXT:   %init = load atomic i64, ptr @counter monotonic, align 8: icv:1 ici:1
; TID: {{^cas_loop$}}
; TID-NEXT:   %old = phi i64 [ %init, %alloc_id ], [ %prev, %cas_loop ]: icv:1 ici:1
; TID-NEXT:   %next = add nuw i64 %old, 1: icv:1 ici:1
; TID-NEXT:   %cx = cmpxchg weak ptr @counter, i64 %old, i64 %next monotonic monotonic, align 8: icv:1 ici:1
; TID-NEXT:   %prev = extractvalue { i64, i1 } %cx, 0: icv:1 ici:1
; TID-NEXT:   %ok = extractvalue { i64, i1 } %cx, 1: icv:1 ici:1
; TID: {{^got_id$}}
; TID-NEXT:   store i64 %next, ptr @tls_id, align 8: icv:1 ici:1

; LATE: ptr %arg: icv:0
; LATE: {{^entry$}}
; LATE-NEXT:   %init = load atomic i64, ptr @counter_late monotonic, align 8: icv:1 ici:1
; LATE: {{^cas_loop$}}
; LATE-NEXT:   %old = phi i64 [ %init, %entry ], [ %prev, %cas_loop ]: icv:1 ici:1
; LATE-NEXT:   %next = add nuw i64 %old, 1: icv:1 ici:1
; LATE-NEXT:   %cx = cmpxchg weak ptr @counter_late, i64 %old, i64 %next monotonic monotonic, align 8: icv:1 ici:1
; LATE-NEXT:   %prev = extractvalue { i64, i1 } %cx, 0: icv:1 ici:1
; LATE-NEXT:   %ok = extractvalue { i64, i1 } %cx, 1: icv:1 ici:1
; LATE: {{^got_id$}}
; LATE-NEXT:   store i64 %next, ptr @tls_id_late, align 8: icv:1 ici:1

; TLS: ptr %arg: icv:0
; TLS: {{^entry$}}
; TLS-NEXT:   %tls = call ptr @llvm.threadlocal.address.p0(ptr @tls_intrinsic): icv:1 ici:1
; TLS: {{^alloc_id$}}
; TLS-NEXT:   %init = load atomic i64, ptr @counter_tls monotonic, align 8: icv:1 ici:1
; TLS: {{^cas_loop$}}
; TLS-NEXT:   %old = phi i64 [ %init, %alloc_id ], [ %prev, %cas_loop ]: icv:1 ici:1
; TLS-NEXT:   %next = add nuw i64 %old, 1: icv:1 ici:1
; TLS-NEXT:   %cx = cmpxchg weak ptr @counter_tls, i64 %old, i64 %next monotonic monotonic, align 8: icv:1 ici:1
; TLS-NEXT:   %prev = extractvalue { i64, i1 } %cx, 0: icv:1 ici:1
; TLS-NEXT:   %ok = extractvalue { i64, i1 } %cx, 1: icv:1 ici:1
; TLS: {{^got_id$}}
; TLS-NEXT:   store i64 %next, ptr %tls, align 8: icv:1 ici:1

; ACTIVE: double %x: icv:0
; ACTIVE: {{^cas_loop$}}
; ACTIVE:   %cx = cmpxchg ptr @float_state, i64 %old, i64 %next acq_rel acquire, align 8: icv:0 ici:0

; SHARED: ptr %arg: icv:0
; SHARED: {{^entry$}}
; SHARED-NEXT:   %init = load atomic i64, ptr @shared_counter monotonic, align 8: icv:0 ici:0
; SHARED:   %cx = cmpxchg weak ptr @shared_counter, i64 %init, i64 %next monotonic monotonic, align 8: icv:1 ici:0

; ESCAPED: ptr %arg: icv:0
; ESCAPED: {{^entry$}}
; ESCAPED-NEXT:   %init = load atomic i64, ptr @counter_escaped monotonic, align 8: icv:0 ici:0
; ESCAPED:   %cx = cmpxchg weak ptr @counter_escaped, i64 %init, i64 %next monotonic monotonic, align 8: icv:1 ici:0
; ESCAPED:   store i64 %next, ptr @tls_escaped, align 8: icv:1 ici:0
