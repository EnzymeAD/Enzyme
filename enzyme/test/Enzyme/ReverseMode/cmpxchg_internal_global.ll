; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | FileCheck %s

; Differentiating a helper with an internal integer counter cmpxchg loop and
; internal TLS slot in split reverse mode must prove the CAS loop inactive in
; both the augmented primal and the reverse gradient passes (recording augmented
; clones in CloneOrigin so both passes agree on internal global activity).

@counter = internal global i64 1, align 8
@tls_id = internal thread_local global i64 0, align 8

define void @helper(ptr %x) noinline {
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
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %x, align 8
  ret void
}

declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @caller(ptr %x, ptr %dx) {
entry:
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @helper, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx)
  call void (ptr, ...) @__enzyme_reverse(ptr @helper, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %tape)
  ret void
}

; CHECK-LABEL: define internal {{.*}}@augmented_helper(
; CHECK: cmpxchg weak ptr @counter
; CHECK: store i64 %next, ptr @tls_id, align 8

; CHECK-LABEL: define internal void @diffehelper(
; CHECK-NOT: cmpxchg
; CHECK: invertentry:
; CHECK-NEXT: ret void
; CHECK-NOT: cmpxchg
; CHECK: invertdone:
; CHECK: fmul fast double
; CHECK-NOT: cmpxchg
; CHECK: }
