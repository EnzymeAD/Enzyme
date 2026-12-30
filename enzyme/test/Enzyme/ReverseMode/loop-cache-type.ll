; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-max-type-depth=2 -passes="enzyme" -S 2>&1 | FileCheck %s --check-prefix=DEPTH2; fi

declare ptr @__enzyme_augmentfwd(...)

define double @sq(ptr %p) noinline {
  %v = load double, ptr %p, align 8
  %s = fmul double %v, %v
  store double %s, ptr %p, align 8
  ret double %s
}

; Each iteration of the loop caches an integer, a double, a pointer with its
; shadow and the tape of a call. The caches of the integer and of the double
; are typed as pointers to them, and the others are not typed: the cache of the
; tape is not one of the doubles which the call returns.
define void @loop(ptr %pp, ptr %x, ptr %ip, i64 %n) {
entry:
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %i.next, %body ]
  %gi = getelementptr inbounds i64, ptr %ip, i64 %i
  %idx = load i64, ptr %gi, align 8
  store i64 0, ptr %gi, align 8
  %gx = getelementptr inbounds double, ptr %x, i64 %idx
  %v = load double, ptr %gx, align 8
  %vv = fmul double %v, %v
  store double %vv, ptr %gx, align 8
  %gp = getelementptr inbounds ptr, ptr %pp, i64 %i
  %p = load ptr, ptr %gp, align 8
  store ptr null, ptr %gp, align 8
  %r = call double @sq(ptr %p)
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %body

exit:
  ret void
}

; The number of iterations of the inner loop depends on the outer loop, so the
; cache has two levels: a pointer to pointers to doubles.
define void @triangle(ptr %x, i64 %n) {
entry:
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %gx = getelementptr inbounds double, ptr %x, i64 %j
  %v = load double, ptr %gx, align 8
  %vv = fmul double %v, %v
  store double %vv, ptr %gx, align 8
  %j.next = add nuw nsw i64 %j, 1
  %idone = icmp ugt i64 %j.next, %i
  br i1 %idone, label %latch, label %inner

latch:
  %i.next = add nuw nsw i64 %i, 1
  %odone = icmp eq i64 %i.next, %n
  br i1 %odone, label %exit, label %outer

exit:
  ret void
}

define void @caller(ptr %pp, ptr %dpp, ptr %x, ptr %dx, ptr %ip, i64 %n) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @loop, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %ip, i64 %n)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @triangle, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  ret void
}

; CHECK-LABEL: define internal ptr @augmented_loop(
; CHECK:        %[[T:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{[^,]+}}), !enzyme_cache_alloc !{{[0-9]+$}}
; CHECK:        store ptr %[[T]], ptr %r_augmented_cache
; CHECK:        %[[DP:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{[^,]+}}), !enzyme_cache_alloc !{{[0-9]+$}}
; CHECK:        store ptr %[[DP]], ptr %"p'ipl_cache"
; CHECK:        %[[IDX:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{.+}}), {{.*}}!enzyme_type ![[PI:[0-9]+]]
; CHECK:        store ptr %[[IDX]], ptr %idx_cache
; CHECK:        %[[V:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{.+}}), {{.*}}!enzyme_type ![[PF:[0-9]+]]
; CHECK:        store ptr %[[V]], ptr %v_cache
; CHECK:        %[[P:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{[^,]+}}), !enzyme_cache_alloc !{{[0-9]+$}}
; CHECK:        store ptr %[[P]], ptr %p_cache

; CHECK-LABEL: define internal ptr @augmented_triangle(
; CHECK:        %[[OUTER:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{.+}}), {{.*}}!enzyme_type ![[PPF:[0-9]+]]
; CHECK:        store ptr %[[OUTER]], ptr %v_cache
; CHECK:        %{{.+}} = {{.*}}call noalias nonnull ptr @malloc(i64 %{{[^,]+}}), !enzyme_cache_alloc !{{[0-9]+$}}

; CHECK-DAG: ![[PI]] = !{!"Unknown", i32 -1, ![[PI1:[0-9]+]]}
; CHECK-DAG: ![[PI1]] = !{!"Pointer", i32 -1, ![[I:[0-9]+]]}
; CHECK-DAG: ![[I]] = !{!"Integer"}
; CHECK-DAG: ![[PF]] = !{!"Unknown", i32 -1, ![[PF1:[0-9]+]]}
; CHECK-DAG: ![[PF1]] = !{!"Pointer", i32 -1, ![[F:[0-9]+]]}
; CHECK-DAG: ![[F]] = !{!"Float@double"}
; CHECK-DAG: ![[PPF]] = !{!"Unknown", i32 -1, ![[PPF1:[0-9]+]]}
; CHECK-DAG: ![[PPF1]] = !{!"Pointer", i32 -1, ![[PF1]]}

; DEPTH2-NOT: not handling more than
; DEPTH2-LABEL: define internal ptr @augmented_loop(
; DEPTH2:        %[[DIDX:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{.+}}), {{.*}}!enzyme_type !
; DEPTH2:        store ptr %[[DIDX]], ptr %idx_cache
; DEPTH2:        %[[DV:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{.+}}), {{.*}}!enzyme_type !
; DEPTH2:        store ptr %[[DV]], ptr %v_cache
; DEPTH2-LABEL: define internal ptr @augmented_triangle(
; DEPTH2:        %[[DOUTER:.+]] = {{.*}}call noalias nonnull ptr @malloc(i64 %{{[^,]+}}), !enzyme_cache_alloc !{{[0-9]+$}}
; DEPTH2:        store ptr %[[DOUTER]], ptr %v_cache
