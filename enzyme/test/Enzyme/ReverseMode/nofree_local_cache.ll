; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; Verify that an enzyme_nofree reverse pass still frees allocations it creates
; itself (per-iteration branch caches, dynamic loop limit caches, and
; backwards-only shadow allocations), while not freeing the tape or any
; tape-owned caches or shadows.

@g_escaped = global ptr null, align 8
@fmt2 = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"

declare i32 @printf(ptr, ...)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; 1. Loop with data-dependent branches: the reverse pass allocates its own
;    per-iteration branch caches (issue #4307) in addition to reading the
;    tape-owned cache of x[i].
define void @f_branch(ptr nocapture readonly %x, i32 %n, ptr nocapture writeonly %out) noinline {
entry:
  %cmp0 = icmp sgt i32 %n, 0
  br i1 %cmp0, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %latch ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %latch ]
  %idx = zext i32 %i to i64
  %p = getelementptr inbounds double, ptr %x, i64 %idx
  %v = load double, ptr %p, align 8
  %c1 = fcmp olt double %v, 6.000000e-01
  br i1 %c1, label %b1, label %check2

b1:
  %v1 = fmul double %v, %v
  br label %latch

check2:
  %c2 = fcmp olt double %v, 9.000000e-01
  br i1 %c2, label %b2, label %check3

b2:
  %v2a = fmul double %v, %v
  %v2 = fmul double %v2a, %v
  br label %latch

check3:
  %c3 = fcmp olt double %v, 1.100000e+00
  br i1 %c3, label %b3, label %latch

b3:
  %v3 = fmul double %v, 2.000000e+00
  br label %latch

latch:
  %vres = phi double [ %v1, %b1 ], [ %v2, %b2 ], [ %v3, %b3 ], [ %v, %check3 ]
  %s.next = fadd double %s, %vres
  %inc = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %s.out = phi double [ 0.0, %entry ], [ %s.next, %latch ]
  store double %s.out, ptr %out, align 8
  ret void
}

; 2. Nested loop with dynamic inner trip count: the reverse pass allocates its
;    own loopLimit cache while reading tape-owned loop caches.
define void @f_dynloop(ptr nocapture readonly %x, i32 %n, ptr nocapture writeonly %out) noinline {
entry:
  %cmp0 = icmp sgt i32 %n, 0
  br i1 %cmp0, label %outer, label %exit

outer:
  %i = phi i32 [ 0, %entry ], [ %inc, %outer.latch ]
  %s = phi double [ 0.0, %entry ], [ %s.inner, %outer.latch ]
  %idx = zext i32 %i to i64
  %p = getelementptr inbounds double, ptr %x, i64 %idx
  %v0 = load double, ptr %p, align 8
  br label %inner

inner:
  %v = phi double [ %v0, %outer ], [ %vhalf, %inner ]
  %si = phi double [ %s, %outer ], [ %si.next, %inner ]
  %vhalf = fmul double %v, 5.000000e-01
  %sq = fmul double %vhalf, %vhalf
  %si.next = fadd double %si, %sq
  %cont = fcmp ogt double %vhalf, 3.000000e-01
  br i1 %cont, label %inner, label %outer.latch

outer.latch:
  %s.inner = phi double [ %si.next, %inner ]
  %inc = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %inc, %n
  br i1 %done, label %exit, label %outer

exit:
  %s.out = phi double [ 0.0, %entry ], [ %s.inner, %outer.latch ]
  store double %s.out, ptr %out, align 8
  ret void
}

; 3. Temporary heap allocation with guaranteed free: the reverse pass allocates
;    a backwards-only shadow and must free it even under enzyme_nofree.
define void @f_bshadow(ptr nocapture readonly %x, i32 %n, ptr nocapture writeonly %out) noinline {
entry:
  %n64 = sext i32 %n to i64
  %bytes = shl nsw i64 %n64, 3
  %tmp = call noalias ptr @malloc(i64 %bytes)
  br label %loop1

loop1:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop1 ]
  %px = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %px, align 8
  %sq = fmul double %v, %v
  %pt = getelementptr inbounds double, ptr %tmp, i64 %i
  store double %sq, ptr %pt, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp1 = icmp eq i64 %inc, %n64
  br i1 %cmp1, label %loop2, label %loop1

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %jnc, %loop2 ]
  %s = phi double [ 0.0, %loop1 ], [ %s.next, %loop2 ]
  %pt2 = getelementptr inbounds double, ptr %tmp, i64 %j
  %tv = load double, ptr %pt2, align 8
  %s.next = fadd double %s, %tv
  %jnc = add nuw nsw i64 %j, 1
  %cmp2 = icmp eq i64 %jnc, %n64
  br i1 %cmp2, label %exit, label %loop2

exit:
  call void @free(ptr %tmp)
  store double %s.next, ptr %out, align 8
  ret void
}

; 4. Conditionally freed / escaping heap allocation: its shadow is allocated in
;    the forward pass and stored in the tape, so enzyme_nofree must NOT free it.
define void @f_tapeshadow(ptr nocapture readonly %x, i32 %n, i1 %do_free, ptr nocapture writeonly %out) noinline {
entry:
  %n64 = sext i32 %n to i64
  %bytes = shl nsw i64 %n64, 3
  %tmp = call noalias ptr @malloc(i64 %bytes)
  br label %loop1

loop1:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop1 ]
  %px = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %px, align 8
  %sq = fmul double %v, %v
  %pt = getelementptr inbounds double, ptr %tmp, i64 %i
  store double %sq, ptr %pt, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp1 = icmp eq i64 %inc, %n64
  br i1 %cmp1, label %loop2, label %loop1

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %jnc, %loop2 ]
  %s = phi double [ 0.0, %loop1 ], [ %s.next, %loop2 ]
  %pt2 = getelementptr inbounds double, ptr %tmp, i64 %j
  %tv = load double, ptr %pt2, align 8
  %s.next = fadd double %s, %tv
  %jnc = add nuw nsw i64 %j, 1
  %cmp2 = icmp eq i64 %jnc, %n64
  br i1 %cmp2, label %maybe_free, label %loop2

maybe_free:
  br i1 %do_free, label %do.free, label %do.escape

do.free:
  call void @free(ptr %tmp)
  br label %exit

do.escape:
  store ptr %tmp, ptr @g_escaped, align 8
  br label %exit

exit:
  store double %s.next, ptr %out, align 8
  ret void
}

define i32 @main() {
entry:
  %x = alloca [2 x double], align 8
  %dx = alloca [2 x double], align 8
  %out = alloca double, align 8
  %dout = alloca double, align 8
  %tape = alloca ptr, align 8
  %x0 = getelementptr inbounds [2 x double], ptr %x, i64 0, i64 0
  %x1 = getelementptr inbounds [2 x double], ptr %x, i64 0, i64 1
  %dx0 = getelementptr inbounds [2 x double], ptr %dx, i64 0, i64 0
  %dx1 = getelementptr inbounds [2 x double], ptr %dx, i64 0, i64 1

  ; 1. @f_branch: x = [0.5, 0.75] -> d/dx = [1.0, 1.6875]
  store double 5.000000e-01, ptr %x0, align 8
  store double 7.500000e-01, ptr %x1, align 8
  call void (...) @__enzyme_augmentfwd(ptr @f_branch, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_branch, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %tape)
  %b10 = load double, ptr %dx0, align 8
  %b11 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %b10, double %b11)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_branch, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  %b20 = load double, ptr %dx0, align 8
  %b21 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %b20, double %b21)

  ; 2. @f_dynloop: x = [1.0, 2.0]
  store double 1.0, ptr %x0, align 8
  store double 2.0, ptr %x1, align 8
  call void (...) @__enzyme_augmentfwd(ptr @f_dynloop, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_dynloop, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %tape)
  %d10 = load double, ptr %dx0, align 8
  %d11 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %d10, double %d11)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_dynloop, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  %d20 = load double, ptr %dx0, align 8
  %d21 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %d20, double %d21)

  ; 3. @f_bshadow: x = [1.0, 2.0] -> d/dx = [2.0, 4.0]
  call void (...) @__enzyme_augmentfwd(ptr @f_bshadow, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_bshadow, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %tape)
  %bs10 = load double, ptr %dx0, align 8
  %bs11 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %bs10, double %bs11)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_bshadow, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  %bs20 = load double, ptr %dx0, align 8
  %bs21 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %bs20, double %bs21)

  ; 4. @f_tapeshadow: x = [1.0, 2.0] -> d/dx = [2.0, 4.0]
  call void (...) @__enzyme_augmentfwd(ptr @f_tapeshadow, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, i1 true, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_tapeshadow, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, i1 true, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %tape)
  %ts10 = load double, ptr %dx0, align 8
  %ts11 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %ts10, double %ts11)
  store double 0.0, ptr %dx0, align 8
  store double 0.0, ptr %dx1, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_reverse(ptr @f_tapeshadow, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 2, i1 true, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_tape", ptr %tape)
  %ts20 = load double, ptr %dx0, align 8
  %ts21 = load double, ptr %dx1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %ts20, double %ts21)

  ret i32 0
}

; EXEC: 1.00 1.69
; EXEC-NEXT: 1.00 1.69
; EXEC-NEXT: 0.62 1.31
; EXEC-NEXT: 0.62 1.31
; EXEC-NEXT: 2.00 4.00
; EXEC-NEXT: 2.00 4.00
; EXEC-NEXT: 2.00 4.00
; EXEC-NEXT: 2.00 4.00

; CHECK-LABEL: define i32 @main()
; CHECK:   call void @[[BR_NF:diffef_branch[^(\s]*]](
; CHECK:   call void @[[BR_FREE:diffef_branch[^(\s]*]](
; CHECK:   call void @[[DL_NF:diffef_dynloop[^(\s]*]](
; CHECK:   call void @[[DL_FREE:diffef_dynloop[^(\s]*]](
; CHECK:   call void @[[BS_NF:diffef_bshadow[^(\s]*]](
; CHECK:   call void @[[BS_FREE:diffef_bshadow[^(\s]*]](
; CHECK:   call void @[[TS_NF:diffef_tapeshadow[^(\s]*]](
; CHECK:   call void @[[TS_FREE:diffef_tapeshadow[^(\s]*]](

; 1. @f_branch (nofree): allocates its own branch caches and frees them,
;    without freeing %tapeArg or the tape-owned cache.
; CHECK: define internal void @[[BR_NF]]({{.*}}nofree{{.*}}readonly{{.*}}%tapeArg)
; CHECK-NOT: @free(
; CHECK:   call {{.*}}ptr @malloc({{.*}}!enzyme_cache_alloc ![[BR_ID1:[0-9]+]]
; CHECK:   call {{.*}}ptr @malloc({{.*}}!enzyme_cache_alloc ![[BR_ID2:[0-9]+]]
; CHECK-NOT: @free(
; CHECK:   call void @free({{.*}}!enzyme_cache_free ![[BR_ID1]]
; CHECK:   call void @free({{.*}}!enzyme_cache_free ![[BR_ID2]]
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[BR_FREE]](
; CHECK:   call void @free(ptr {{.*}}%tapeArg)
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK: {{^}$}}

; 2. @f_dynloop (nofree): allocates and frees its own loopLimit cache without
;    freeing %tapeArg or the tape-owned loop caches.
; CHECK: define internal void @[[DL_NF]]({{.*}}nofree{{.*}}readonly{{.*}}%tapeArg)
; CHECK-NOT: @free(
; CHECK:   call {{.*}}ptr @malloc({{.*}}!enzyme_cache_alloc ![[DL_ID:[0-9]+]]
; CHECK-NOT: @free(
; CHECK:   call void @free({{.*}}!enzyme_cache_free ![[DL_ID]]
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[DL_FREE]](
; CHECK:   call void @free(ptr {{.*}}%tapeArg)
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK: {{^}$}}

; 3. @f_bshadow (nofree): allocates and frees its own backwards-only shadow
;    without freeing %tapeArg or the tape-owned cache.
; CHECK: define internal void @[[BS_NF]]({{.*}}nofree{{.*}}readonly{{.*}}%tapeArg)
; CHECK-NOT: @free(
; CHECK:   call {{.*}}ptr @{{(malloc|calloc)}}({{.*}}!enzyme_cache_alloc ![[BS_ID:[0-9]+]]
; CHECK-NOT: @free(
; CHECK:   call void @free({{.*}}!enzyme_cache_free ![[BS_ID]]
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[BS_FREE]](
; CHECK:   call void @free(ptr {{.*}}%tapeArg)
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK: {{^}$}}

; 4. @f_tapeshadow (nofree): shadow is owned by the tape, so no @free at all.
; CHECK: define internal void @[[TS_NF]]({{.*}}nofree{{.*}}readonly{{.*}}%tapeArg)
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[TS_FREE]](
; CHECK:   call void @free(ptr {{.*}}%tapeArg)
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK:   call void @free({{.*}}!enzyme_cache_free
; CHECK: {{^}$}}
