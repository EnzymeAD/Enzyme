; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-coalesce-tape=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=NOCOALESCE; fi

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @__enzyme_autodiff(...)

; Three mutually exclusive branches each cache a double: the three share a
; slot, { double } instead of { double, double, double }. The tape stays a
; struct of one slot, so that each of the values keeps an extractvalue of its
; own in the reverse pass.
define void @mutually_exclusive_scalar(ptr %p, i32 %tag) noinline {
entry:
  switch i32 %tag, label %b2 [
    i32 0, label %b0
    i32 1, label %b1
  ]

b0:
  %v0 = load double, ptr %p, align 8
  %s0 = fmul double %v0, %v0
  store double %s0, ptr %p, align 8
  ret void

b1:
  %v1 = load double, ptr %p, align 8
  %s1 = fmul double %v1, %v1
  %s1b = fmul double %s1, %v1
  store double %s1b, ptr %p, align 8
  ret void

b2:
  %v2 = load double, ptr %p, align 8
  %a2 = fadd double %v2, 1.0
  %s2 = fmul double %a2, %v2
  store double %s2, ptr %p, align 8
  ret void
}

; One branch caches two doubles and the other one: { double, double } instead
; of { double, double, double }.
define void @mutually_exclusive_pair(ptr %p, ptr %q, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %a = load double, ptr %p, align 8
  %b = load double, ptr %q, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %p, align 8
  store double %ab, ptr %q, align 8
  ret void

else:
  %e = load double, ptr %p, align 8
  %ee = fmul double %e, %e
  store double %ee, ptr %p, align 8
  ret void
}

; Two mutually exclusive branches each cache an integer and a double: the
; integers share a slot and so do the doubles, { i64, double } instead of
; { i64, double, i64, double }.
define void @mutually_exclusive_int(ptr %p, ptr %ip, ptr %jp, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %i = load i64, ptr %ip, align 8
  %g1 = getelementptr inbounds double, ptr %p, i64 %i
  %v1 = load double, ptr %g1, align 8
  %s1 = fmul double %v1, %v1
  store double %s1, ptr %g1, align 8
  store i64 0, ptr %ip, align 8
  ret void

else:
  %j = load i64, ptr %jp, align 8
  %g2 = getelementptr inbounds double, ptr %p, i64 %j
  %v2 = load double, ptr %g2, align 8
  %s2 = fmul double %v2, %v2
  store double %s2, ptr %g2, align 8
  store i64 0, ptr %jp, align 8
  ret void
}

; A call of the function can run all three of the blocks which cache a double,
; as each reaches the next (the first through a loop), so no two of the doubles
; share a slot. The last block precedes the second in the function, so that
; its tape value is seen before that of a block which reaches it.
define void @sequential_not_coalesced(ptr %p, ptr %q, i64 %n, i1 %c) noinline {
entry:
  br i1 %c, label %first, label %last

first:
  %a = load double, ptr %p, align 8
  %aa = fmul double %a, %a
  store double %aa, ptr %p, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %first ], [ %i.next, %latch ]
  br label %latch

latch:
  %i.next = add nuw nsw i64 %i, 1
  %exit = icmp eq i64 %i.next, %n
  br i1 %exit, label %second, label %loop

last:
  %e = load double, ptr %p, align 8
  %ee = fmul double %e, %e
  store double %ee, ptr %p, align 8
  ret void

second:
  %b = load double, ptr %q, align 8
  %bb = fmul double %b, %b
  store double %bb, ptr %q, align 8
  br label %last
}

; Each of two branches within a loop caches a double per iteration, and both
; can run in a call of the function: the loop caches do not share a slot.
define void @loop_branches_not_coalesced(ptr %p, ptr %q, i64 %n) noinline {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %bit = trunc i64 %i to i1
  br i1 %bit, label %odd, label %even

odd:
  %vo = load double, ptr %p, align 8
  %so = fmul double %vo, %vo
  store double %so, ptr %p, align 8
  br label %latch

even:
  %ve = load double, ptr %q, align 8
  %se = fmul double %ve, %ve
  store double %se, ptr %q, align 8
  br label %latch

latch:
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; The tapes of the calls, which are returned by value, are coalesced.
define void @subcall_wrapper(ptr %p, ptr %q, i1 %c, i32 %tag) {
  call void @mutually_exclusive_pair(ptr %p, ptr %q, i1 %c)
  call void @mutually_exclusive_scalar(ptr %p, i32 %tag)
  %x = load double, ptr %p, align 8
  %xx = fmul double %x, %x
  store double %xx, ptr %p, align 8
  ret void
}

; Two mutually exclusive branches each cache the shadow of a pointer and a
; double. What a pointer points to is not known here, so the pointers do not
; share a slot, while the doubles do: { ptr, ptr, double }.
define void @mutually_exclusive_ptr(ptr %pp, ptr %qq, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %p1 = load ptr, ptr %pp, align 8
  %v1 = load double, ptr %p1, align 8
  %s1 = fmul double %v1, %v1
  store double %s1, ptr %p1, align 8
  store ptr null, ptr %pp, align 8
  ret void

else:
  %p2 = load ptr, ptr %qq, align 8
  %v2 = load double, ptr %p2, align 8
  %s2 = fmul double %v2, %v2
  store double %s2, ptr %p2, align 8
  store ptr null, ptr %qq, align 8
  ret void
}

; A call of the same function in each of two mutually exclusive branches: the
; tapes of the two calls share a slot, { double } instead of { double, double }.
define void @sq(ptr %p) noinline {
  %v = load double, ptr %p, align 8
  %s = fmul double %v, %v
  store double %s, ptr %p, align 8
  ret void
}

define void @subcall_same(ptr %p, ptr %q, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  call void @sq(ptr %p)
  ret void

else:
  call void @sq(ptr %q)
  ret void
}

; Calls of different functions: the tapes of the two calls do not share a slot.
define void @cube(ptr %p) noinline {
  %v = load double, ptr %p, align 8
  %s = fmul double %v, %v
  %t = fmul double %s, %v
  store double %t, ptr %p, align 8
  ret void
}

define void @subcall_cross(ptr %p, ptr %q, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  call void @sq(ptr %p)
  ret void

else:
  call void @cube(ptr %q)
  ret void
}

; A loop in each of two mutually exclusive branches and a loop which runs after
; either of them each cache a double per iteration. The caches of the two
; branches share a slot and that of the last loop has its own: { ptr, ptr }
; instead of { ptr, ptr, ptr }.
define void @loops_in_branches(ptr %p, ptr %q, i64 %n, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  br label %ploop

ploop:
  %i = phi i64 [ 0, %then ], [ %i.next, %ploop ]
  %gp = getelementptr inbounds double, ptr %p, i64 %i
  %vp = load double, ptr %gp, align 8
  %sp = fmul double %vp, %vp
  store double %sp, ptr %gp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %pdone = icmp eq i64 %i.next, %n
  br i1 %pdone, label %rloop, label %ploop

else:
  br label %qloop

qloop:
  %j = phi i64 [ 0, %else ], [ %j.next, %qloop ]
  %gq = getelementptr inbounds double, ptr %q, i64 %j
  %vq = load double, ptr %gq, align 8
  %sq = fmul double %vq, %vq
  store double %sq, ptr %gq, align 8
  %j.next = add nuw nsw i64 %j, 1
  %qdone = icmp eq i64 %j.next, %n
  br i1 %qdone, label %rloop, label %qloop

rloop:
  %k = phi i64 [ 0, %ploop ], [ 0, %qloop ], [ %k.next, %rloop ]
  %gr = getelementptr inbounds double, ptr %p, i64 %k
  %vr = load double, ptr %gr, align 8
  %sr = fmul double %vr, %vr
  store double %sr, ptr %gr, align 8
  %k.next = add nuw nsw i64 %k, 1
  %rdone = icmp eq i64 %k.next, %n
  br i1 %rdone, label %exit, label %rloop

exit:
  ret void
}

; The loop of one branch caches a double per iteration and the loop of the
; other an integer: a cache of doubles and a cache of integers do not share a
; slot.
define void @loops_int_double(ptr %p, ptr %ip, i64 %n, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  br label %ploop

ploop:
  %i = phi i64 [ 0, %then ], [ %i.next, %ploop ]
  %gp = getelementptr inbounds double, ptr %p, i64 %i
  %vp = load double, ptr %gp, align 8
  %sp = fmul double %vp, %vp
  store double %sp, ptr %gp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %pdone = icmp eq i64 %i.next, %n
  br i1 %pdone, label %exit, label %ploop

else:
  br label %qloop

qloop:
  %j = phi i64 [ 0, %else ], [ %j.next, %qloop ]
  %gi = getelementptr inbounds i64, ptr %ip, i64 %j
  %idx = load i64, ptr %gi, align 8
  store i64 0, ptr %gi, align 8
  %gq = getelementptr inbounds double, ptr %p, i64 %idx
  %vq = load double, ptr %gq, align 8
  %sq = fadd double %vq, 1.000000e+00
  store double %sq, ptr %gq, align 8
  %j.next = add nuw nsw i64 %j, 1
  %qdone = icmp eq i64 %j.next, %n
  br i1 %qdone, label %exit, label %qloop

exit:
  ret void
}

; Both branches cache a double per iteration, one of them in a loop whose
; number of iterations depends on the loop around it. The cache of that loop
; nest has two levels, a pointer to pointers to doubles, so it does not share a
; slot with the cache of the single loop, a pointer to doubles.
define void @loops_of_depths(ptr %p, i64 %n, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  br label %outer

outer:
  %i = phi i64 [ 0, %then ], [ %i.next, %latch ]
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %gp = getelementptr inbounds double, ptr %p, i64 %j
  %vp = load double, ptr %gp, align 8
  %sp = fmul double %vp, %vp
  store double %sp, ptr %gp, align 8
  %j.next = add nuw nsw i64 %j, 1
  %idone = icmp ugt i64 %j.next, %i
  br i1 %idone, label %latch, label %inner

latch:
  %i.next = add nuw nsw i64 %i, 1
  %odone = icmp eq i64 %i.next, %n
  br i1 %odone, label %exit, label %outer

else:
  br label %qloop

qloop:
  %k = phi i64 [ 0, %else ], [ %k.next, %qloop ]
  %gq = getelementptr inbounds double, ptr %p, i64 %k
  %vq = load double, ptr %gq, align 8
  %sq = fmul double %vq, %vq
  store double %sq, ptr %gq, align 8
  %k.next = add nuw nsw i64 %k, 1
  %qdone = icmp eq i64 %k.next, %n
  br i1 %qdone, label %exit, label %qloop

exit:
  ret void
}

; Two mutually exclusive branches each cache a pointer, the argument of a call,
; which has the `enzyme_type` that the cache of a loop of doubles is given. Only
; the cache of a loop is told apart by its `enzyme_type`, so the pointers do not
; share a slot, nor do their shadows, while the tapes of the calls do:
; { double, ptr, ptr, ptr, ptr }.
define void @mutually_exclusive_typed_ptr(ptr %pp, ptr %qq, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %p1 = load ptr, ptr %pp, align 8, !enzyme_type !2
  store ptr null, ptr %pp, align 8
  call void @sq(ptr %p1)
  ret void

else:
  %p2 = load ptr, ptr %qq, align 8, !enzyme_type !2
  store ptr null, ptr %qq, align 8
  call void @sq(ptr %p2)
  ret void
}

; Two mutually exclusive branches each cache a { i64, i64 } with DIFFERENT
; `enzyme_truetype`s ({ double, i64 } vs { i64, double }): same
; LLVM type, different Enzyme types, so they must not share a slot.
define void @mutually_exclusive_diff_truetype(ptr %p, ptr %q, ptr %out, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %a1 = load { i64, i64 }, ptr %p, align 8, !enzyme_truetype !0
  %b1 = extractvalue { i64, i64 } %a1, 0
  %v1 = bitcast i64 %b1 to double
  %i1 = extractvalue { i64, i64 } %a1, 1
  %g1 = getelementptr inbounds double, ptr %out, i64 %i1
  %s1 = fmul double %v1, %v1
  store double %s1, ptr %g1, align 8
  store { i64, i64 } zeroinitializer, ptr %p, align 8
  ret void

else:
  %a2 = load { i64, i64 }, ptr %q, align 8, !enzyme_truetype !1
  %i2 = extractvalue { i64, i64 } %a2, 0
  %b2 = extractvalue { i64, i64 } %a2, 1
  %v2 = bitcast i64 %b2 to double
  %g2 = getelementptr inbounds double, ptr %out, i64 %i2
  %s2 = fmul double %v2, %v2
  store double %s2, ptr %g2, align 8
  store { i64, i64 } zeroinitializer, ptr %q, align 8
  ret void
}

; Two mutually exclusive branches each cache a { double, i64 } struct with the
; same `enzyme_truetype`: they share a slot ({ { double, i64 } }).
define void @mutually_exclusive_struct_truetype(ptr %p, ptr %q, ptr %out, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %a1 = load { double, i64 }, ptr %p, align 8, !enzyme_truetype !0
  %v1 = extractvalue { double, i64 } %a1, 0
  %i1 = extractvalue { double, i64 } %a1, 1
  %g1 = getelementptr inbounds double, ptr %out, i64 %i1
  %s1 = fmul double %v1, %v1
  store double %s1, ptr %g1, align 8
  store { double, i64 } zeroinitializer, ptr %p, align 8
  ret void

else:
  %a2 = load { double, i64 }, ptr %q, align 8, !enzyme_truetype !0
  %v2 = extractvalue { double, i64 } %a2, 0
  %i2 = extractvalue { double, i64 } %a2, 1
  %g2 = getelementptr inbounds double, ptr %out, i64 %i2
  %s2 = fmul double %v2, %v2
  store double %s2, ptr %g2, align 8
  store { double, i64 } zeroinitializer, ptr %q, align 8
  ret void
}

define void @caller(ptr %p, ptr %dp, ptr %q, ptr %dq, i32 %tag, i1 %c, i64 %n) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_scalar, metadata !"enzyme_dup", ptr %p, ptr %dp, i32 %tag)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_scalar, metadata !"enzyme_dup", ptr %p, ptr %dp, i32 %tag, ptr %t1)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_pair, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_pair, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t2)
  %t3 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_int, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_int, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t3)
  %t4 = call ptr (...) @__enzyme_augmentfwd(ptr @sequential_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, i1 %c)
  call void (...) @__enzyme_reverse(ptr @sequential_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, i1 %c, ptr %t4)
  %t5 = call ptr (...) @__enzyme_augmentfwd(ptr @loop_branches_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n)
  call void (...) @__enzyme_reverse(ptr @loop_branches_not_coalesced, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, ptr %t5)
  call void (...) @__enzyme_autodiff(ptr @subcall_wrapper, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, i32 %tag)
  %t6 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t6)
  %t7 = call ptr (...) @__enzyme_augmentfwd(ptr @subcall_same, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @subcall_same, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t7)
  %t8 = call ptr (...) @__enzyme_augmentfwd(ptr @subcall_cross, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @subcall_cross, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t8)
  %t9 = call ptr (...) @__enzyme_augmentfwd(ptr @loops_in_branches, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, i1 %c)
  call void (...) @__enzyme_reverse(ptr @loops_in_branches, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i64 %n, i1 %c, ptr %t9)
  %t10 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_diff_truetype, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %p, ptr %dp, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_diff_truetype, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %p, ptr %dp, i1 %c, ptr %t10)
  %t11 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_struct_truetype, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %p, ptr %dp, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_struct_truetype, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %p, ptr %dp, i1 %c, ptr %t11)
  %t12 = call ptr (...) @__enzyme_augmentfwd(ptr @loops_int_double, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", ptr %q, i64 %n, i1 %c)
  call void (...) @__enzyme_reverse(ptr @loops_int_double, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", ptr %q, i64 %n, i1 %c, ptr %t12)
  %t13 = call ptr (...) @__enzyme_augmentfwd(ptr @loops_of_depths, metadata !"enzyme_dup", ptr %p, ptr %dp, i64 %n, i1 %c)
  call void (...) @__enzyme_reverse(ptr @loops_of_depths, metadata !"enzyme_dup", ptr %p, ptr %dp, i64 %n, i1 %c, ptr %t13)
  %t14 = call ptr (...) @__enzyme_augmentfwd(ptr @mutually_exclusive_typed_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @mutually_exclusive_typed_ptr, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t14)
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8}
!1 = !{!"Integer", i64 0, !"Float@double", i64 8}
!2 = !{!"Unknown", i32 -1, !3}
!3 = !{!"Pointer", i32 -1, !4}
!4 = !{!"Float@double"}

; CHECK-LABEL: define internal ptr @augmented_mutually_exclusive_scalar(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M1:.+]] = tail call noalias nonnull dereferenceable(8) dereferenceable_or_null(8) ptr @malloc(i64 8)
; CHECK:      b0:
; CHECK-NEXT:   %v0 = load double, ptr %p
; CHECK-NEXT:   store double %v0, ptr %[[M1]], align 8
; CHECK:      b1:
; CHECK-NEXT:   %v1 = load double, ptr %p
; CHECK-NEXT:   store double %v1, ptr %[[M1]], align 8
; CHECK:      b2:
; CHECK-NEXT:   %v2 = load double, ptr %p
; CHECK-NEXT:   store double %v2, ptr %[[M1]], align 8

; CHECK-LABEL: define internal void @diffemutually_exclusive_scalar(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { double }, ptr %tapeArg, align 8
; CHECK:      invertb0:
; CHECK:        extractvalue { double } %truetape, 0
; CHECK:      invertb1:
; CHECK:        extractvalue { double } %truetape, 0
; CHECK:      invertb2:
; CHECK:        extractvalue { double } %truetape, 0

; CHECK-LABEL: define internal void @diffemutually_exclusive_pair(
; CHECK:        %truetape = load { double, double }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffemutually_exclusive_int(
; CHECK:        %truetape = load { i64, double }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffesequential_not_coalesced(
; CHECK:        %truetape = load { double, double, double }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffeloop_branches_not_coalesced(
; CHECK:        %truetape = load { ptr, ptr }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffesubcall_wrapper(
; CHECK:        %[[SUBTAPE1:.+]] = call { double, double } @augmented_mutually_exclusive_pair.{{[0-9]+}}(
; CHECK-NEXT:   %[[SUBTAPE2:.+]] = call { double } @augmented_mutually_exclusive_scalar.{{[0-9]+}}(
; CHECK:        call void @diffemutually_exclusive_scalar.{{[0-9]+}}(ptr %p, ptr %"p'", i32 %tag, { double } %[[SUBTAPE2]])
; CHECK-NEXT:   call void @diffemutually_exclusive_pair.{{[0-9]+}}(ptr %p, ptr %"p'", ptr %q, ptr %"q'", i1 %c, { double, double } %[[SUBTAPE1]])

; CHECK-LABEL: define internal void @diffemutually_exclusive_ptr(
; CHECK:        %truetape = load { ptr, ptr, double }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffesubcall_same(
; CHECK:        %truetape = load { double }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffesubcall_cross(
; CHECK:        %truetape = load { double, double }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffeloops_in_branches(
; CHECK:        %truetape = load { ptr, ptr }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffemutually_exclusive_diff_truetype(
; CHECK:        %truetape = load { { i64, i64 }, { i64, i64 } }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffemutually_exclusive_struct_truetype(
; CHECK:        %truetape = load { { double, i64 } }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffeloops_int_double(
; CHECK:        %truetape = load { ptr, ptr }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffeloops_of_depths(
; CHECK:        %truetape = load { ptr, ptr }, ptr %tapeArg

; CHECK-LABEL: define internal void @diffemutually_exclusive_typed_ptr(
; CHECK:        %truetape = load { double, ptr, ptr, ptr, ptr }, ptr %tapeArg

; NOCOALESCE-LABEL: define internal void @diffemutually_exclusive_scalar(
; NOCOALESCE:        %truetape = load { double, double, double }, ptr %tapeArg

; NOCOALESCE-LABEL: define internal void @diffemutually_exclusive_int(
; NOCOALESCE:        %truetape = load { i64, double, i64, double }, ptr %tapeArg

; NOCOALESCE-LABEL: define internal void @diffesubcall_same(
; NOCOALESCE:        %truetape = load { double, double }, ptr %tapeArg

; NOCOALESCE-LABEL: define internal void @diffeloops_in_branches(
; NOCOALESCE:        %truetape = load { ptr, ptr, ptr }, ptr %tapeArg
