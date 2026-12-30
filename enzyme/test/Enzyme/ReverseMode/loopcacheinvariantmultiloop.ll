; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,loop(loop-deletion),correlated-propagation,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-loop-invariant-cache=0 -passes="enzyme,function(mem2reg,instsimplify,adce,loop(loop-deletion),correlated-propagation,%simplifycfg)" -S | FileCheck %s --check-prefix=DISABLED; fi

; When a load inside a nested loop is invariant in one or more enclosing loops
; (both its address and the underlying memory do not change in those loops),
; omit those loops from the cache dimensions even when multiple remaining loops
; are non-invariant.

declare void @__enzyme_autodiff(...)

; 1. 3-loop nest (k=2, o=3, i=4): w[o*4 + i] is invariant in outer loop k,
;    and varies in both o and i -> 3*4*8 = 96 bytes (not 192).
define void @matmul_w(ptr noalias %w, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop.k

loop.k:
  %k = phi i64 [ 0, %entry ], [ %k.next, %loop.k.latch ]
  %yk.gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk.gep, align 8
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.k ], [ %o.next, %loop.o.latch ]
  %o4 = mul nuw nsw i64 %o, 4
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %loop.o ], [ %i.next, %loop.i ]
  %idx = add nuw nsw i64 %o4, %i
  %w.gep = getelementptr inbounds double, ptr %w, i64 %idx
  %wv = load double, ptr %w.gep, align 8
  %prod = fmul fast double %yk, %wv
  %z.idx = add nuw nsw i64 %idx, %k
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  store double %prod, ptr %z.gep, align 8
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 4
  br i1 %i.cmp, label %loop.o.latch, label %loop.i

loop.o.latch:
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 3
  br i1 %o.cmp, label %loop.k.latch, label %loop.o

loop.k.latch:
  %k.next = add nuw nsw i64 %k, 1
  %k.cmp = icmp eq i64 %k.next, 2
  br i1 %k.cmp, label %exit, label %loop.k

exit:
  store double 1.000000e+00, ptr %w, align 8
  ret void
}

; 2. 4-loop tiled matmul (obt=2, o=3, i=4, ibt=2):
;    inp[(obt*2 + ibt)*4 + i] omits middle loop o -> 2*4*2*8 = 128 bytes (not 384).
;    w[o*4 + i] omits both outer obt and inner ibt -> 3*4*8 = 96 bytes (not 384).
define void @matmul_4d(ptr noalias %inp, ptr noalias %w, ptr noalias %z) {
entry:
  br label %loop.obt

loop.obt:
  %obt = phi i64 [ 0, %entry ], [ %obt.next, %loop.obt.latch ]
  %obt2 = mul nuw nsw i64 %obt, 2
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.obt ], [ %o.next, %loop.o.latch ]
  %o4 = mul nuw nsw i64 %o, 4
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %loop.o ], [ %i.next, %loop.i.latch ]
  %w.idx = add nuw nsw i64 %o4, %i
  %w.gep = getelementptr inbounds double, ptr %w, i64 %w.idx
  br label %loop.ibt

loop.ibt:
  %ibt = phi i64 [ 0, %loop.i ], [ %ibt.next, %loop.ibt ]
  %bt = add nuw nsw i64 %obt2, %ibt
  %bt4 = mul nuw nsw i64 %bt, 4
  %inp.idx = add nuw nsw i64 %bt4, %i
  %inp.gep = getelementptr inbounds double, ptr %inp, i64 %inp.idx
  %iv = load double, ptr %inp.gep, align 8
  %wv = load double, ptr %w.gep, align 8
  %prod = fmul fast double %iv, %wv
  %z.row = mul nuw nsw i64 %bt, 3
  %z.idx = add nuw nsw i64 %z.row, %o
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  %z.old = load double, ptr %z.gep, align 8
  %z.new = fadd fast double %z.old, %prod
  store double %z.new, ptr %z.gep, align 8
  %ibt.next = add nuw nsw i64 %ibt, 1
  %ibt.cmp = icmp eq i64 %ibt.next, 2
  br i1 %ibt.cmp, label %loop.i.latch, label %loop.ibt

loop.i.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 4
  br i1 %i.cmp, label %loop.o.latch, label %loop.i

loop.o.latch:
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 3
  br i1 %o.cmp, label %loop.obt.latch, label %loop.o

loop.obt.latch:
  %obt.next = add nuw nsw i64 %obt, 1
  %obt.cmp = icmp eq i64 %obt.next, 2
  br i1 %obt.cmp, label %exit, label %loop.obt

exit:
  store double 1.000000e+00, ptr %inp, align 8
  store double 1.000000e+00, ptr %w, align 8
  ret void
}

; 3. Two non-adjacent invariant loops (o1=2, i=3, o2=5, j=4):
;    x[i*4 + j] omits both o1 and o2 -> 3*4*8 = 96 bytes (not 960).
define void @two_omitted(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop.o1

loop.o1:
  %o1 = phi i64 [ 0, %entry ], [ %o1.next, %loop.o1.latch ]
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %loop.o1 ], [ %i.next, %loop.i.latch ]
  %i4 = mul nuw nsw i64 %i, 4
  br label %loop.o2

loop.o2:
  %o2 = phi i64 [ 0, %loop.i ], [ %o2.next, %loop.o2.latch ]
  %y.idx = add nuw nsw i64 %o1, %o2
  %y.gep = getelementptr inbounds double, ptr %y, i64 %y.idx
  %yv = load double, ptr %y.gep, align 8
  br label %loop.j

loop.j:
  %j = phi i64 [ 0, %loop.o2 ], [ %j.next, %loop.j ]
  %x.idx = add nuw nsw i64 %i4, %j
  %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
  %xv = load double, ptr %x.gep, align 8
  %prod = fmul fast double %yv, %xv
  %z.idx = add nuw nsw i64 %x.idx, %y.idx
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  store double %prod, ptr %z.gep, align 8
  %j.next = add nuw nsw i64 %j, 1
  %j.cmp = icmp eq i64 %j.next, 4
  br i1 %j.cmp, label %loop.o2.latch, label %loop.j

loop.o2.latch:
  %o2.next = add nuw nsw i64 %o2, 1
  %o2.cmp = icmp eq i64 %o2.next, 5
  br i1 %o2.cmp, label %loop.i.latch, label %loop.o2

loop.i.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 3
  br i1 %i.cmp, label %loop.o1.latch, label %loop.i

loop.o1.latch:
  %o1.next = add nuw nsw i64 %o1, 1
  %o1.cmp = icmp eq i64 %o1.next, 2
  br i1 %o1.cmp, label %exit, label %loop.o1

exit:
  store double 1.000000e+00, ptr %x, align 8
  ret void
}

; 4. Mixed inner and outer invariant loops with a guarded runtime inner loop:
;    for k (0..4): if (m > 0) for j (0..m): for p (0..3): x[2*j]
;    loadScope drops p; InvariantLoopHeaders drops k and clamps m < 0 to 0.
define void @mixed_guarded_subloop(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %m) {
entry:
  br label %loop.k

loop.k:
  %k = phi i64 [ 0, %entry ], [ %k.next, %loop.k.latch ]
  %guard = icmp sgt i64 %m, 0
  br i1 %guard, label %loop.j, label %loop.k.latch

loop.j:
  %j = phi i64 [ 0, %loop.k ], [ %j.next, %loop.j.latch ]
  %j2 = mul nuw nsw i64 %j, 2
  %x.gep = getelementptr inbounds double, ptr %x, i64 %j2
  br label %loop.p

loop.p:
  %p = phi i64 [ 0, %loop.j ], [ %p.next, %loop.p ]
  %xv = load double, ptr %x.gep, align 8
  %y.gep = getelementptr inbounds double, ptr %y, i64 %p
  %yv = load double, ptr %y.gep, align 8
  %prod = fmul fast double %yv, %xv
  %z.idx = add nuw nsw i64 %j, %k
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  store double %prod, ptr %z.gep, align 8
  %p.next = add nuw nsw i64 %p, 1
  %p.cmp = icmp eq i64 %p.next, 3
  br i1 %p.cmp, label %loop.j.latch, label %loop.p

loop.j.latch:
  %j.next = add nuw nsw i64 %j, 1
  %j.cmp = icmp eq i64 %j.next, %m
  br i1 %j.cmp, label %loop.k.latch, label %loop.j

loop.k.latch:
  %k.next = add nuw nsw i64 %k, 1
  %k.cmp = icmp eq i64 %k.next, 4
  br i1 %k.cmp, label %exit, label %loop.k

exit:
  store double 1.000000e+00, ptr %x, align 8
  ret void
}

; 5. Triangular inner loop (0..i) across an omitted middle loop o (i=4, o=3):
;    omits o, allocating one outer pointer array (4*8 = 32 bytes) and one inner
;    chunk per outer iteration i (outside o, not 4*3 = 12 pointers).
define void @tri_outer_mid_inv(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop.i.latch ]
  %i4 = mul nuw nsw i64 %i, 4
  %i.lim = add nuw nsw i64 %i, 1
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.i ], [ %o.next, %loop.o.latch ]
  %y.gep = getelementptr inbounds double, ptr %y, i64 %o
  %yv = load double, ptr %y.gep, align 8
  br label %loop.j

loop.j:
  %j = phi i64 [ 0, %loop.o ], [ %j.next, %loop.j ]
  %x.idx = add nuw nsw i64 %i4, %j
  %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
  %xv = load double, ptr %x.gep, align 8
  %prod = fmul fast double %yv, %xv
  %z.idx = add nuw nsw i64 %x.idx, %o
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  store double %prod, ptr %z.gep, align 8
  %j.next = add nuw nsw i64 %j, 1
  %j.cmp = icmp eq i64 %j.next, %i.lim
  br i1 %j.cmp, label %loop.o.latch, label %loop.j

loop.o.latch:
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 3
  br i1 %o.cmp, label %loop.i.latch, label %loop.o

loop.i.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 4
  br i1 %i.cmp, label %exit, label %loop.i

exit:
  store double 1.000000e+00, ptr %x, align 8
  ret void
}

; 6. Triangular inner loop (0..i) across an omitted middle loop o with a
;    non-affine address x[i*16 + j*j]: copy-ahead does not apply, and
;    InvariantLoopHeaders omits o while keeping a 2-chunk triangular cache
;    allocated per iteration of i (32-byte outer pointer array, not 96).
define void @tri_nonaffine(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop.i.latch ]
  %i16 = mul nuw nsw i64 %i, 16
  %i.lim = add nuw nsw i64 %i, 1
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.i ], [ %o.next, %loop.o.latch ]
  %y.gep = getelementptr inbounds double, ptr %y, i64 %o
  %yv = load double, ptr %y.gep, align 8
  br label %loop.j

loop.j:
  %j = phi i64 [ 0, %loop.o ], [ %j.next, %loop.j ]
  %jj = mul nuw nsw i64 %j, %j
  %x.idx = add nuw nsw i64 %i16, %jj
  %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
  %xv = load double, ptr %x.gep, align 8
  %prod = fmul fast double %yv, %xv
  %z.idx = add nuw nsw i64 %x.idx, %o
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  store double %prod, ptr %z.gep, align 8
  %j.next = add nuw nsw i64 %j, 1
  %j.cmp = icmp eq i64 %j.next, %i.lim
  br i1 %j.cmp, label %loop.o.latch, label %loop.j

loop.o.latch:
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 3
  br i1 %o.cmp, label %loop.i.latch, label %loop.o

loop.i.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 4
  br i1 %i.cmp, label %exit, label %loop.i

exit:
  store double 1.000000e+00, ptr %x, align 8
  ret void
}

; 7. Negative test: middle loop o writes to x, so o cannot be omitted.
;    Must allocate all 2*3*4*8 = 192 bytes.
define void @written_in_middle(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop.i.latch ]
  %i4 = mul nuw nsw i64 %i, 4
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.i ], [ %o.next, %loop.o.latch ]
  %y.gep = getelementptr inbounds double, ptr %y, i64 %o
  %yv = load double, ptr %y.gep, align 8
  br label %loop.j

loop.j:
  %j = phi i64 [ 0, %loop.o ], [ %j.next, %loop.j ]
  %x.idx = add nuw nsw i64 %i4, %j
  %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
  %xv = load double, ptr %x.gep, align 8
  %prod = fmul fast double %yv, %xv
  %z.idx = add nuw nsw i64 %x.idx, %o
  %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
  store double %prod, ptr %z.gep, align 8
  %j.next = add nuw nsw i64 %j, 1
  %j.cmp = icmp eq i64 %j.next, 4
  br i1 %j.cmp, label %loop.o.latch, label %loop.j

loop.o.latch:
  %w.gep = getelementptr inbounds double, ptr %x, i64 %o
  store double %yv, ptr %w.gep, align 8
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 3
  br i1 %o.cmp, label %loop.i.latch, label %loop.o

loop.i.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 2
  br i1 %i.cmp, label %exit, label %loop.i

exit:
  ret void
}

define void @caller(ptr %a, ptr %da, ptr %b, ptr %db, ptr %c, ptr %dc, i64 %m) {
entry:
  call void (...) @__enzyme_autodiff(ptr @matmul_w, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc)
  call void (...) @__enzyme_autodiff(ptr @matmul_4d, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc)
  call void (...) @__enzyme_autodiff(ptr @two_omitted, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc)
  call void (...) @__enzyme_autodiff(ptr @mixed_guarded_subloop, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc, metadata !"enzyme_const", i64 %m)
  call void (...) @__enzyme_autodiff(ptr @tri_outer_mid_inv, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc)
  call void (...) @__enzyme_autodiff(ptr @tri_nonaffine, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc)
  call void (...) @__enzyme_autodiff(ptr @written_in_middle, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_dup", ptr %c, ptr %dc)
  ret void
}
; CHECK-LABEL: define internal void @diffematmul_w(
; CHECK: entry:
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull dereferenceable(96) dereferenceable_or_null(96) ptr @malloc(i64 96), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.k
; CHECK: loop.k:
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %loop.k.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk.gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop.o
; CHECK: loop.o:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop.o.latch ], [ 0, %loop.k ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %o4 = mul nuw nsw i64 %iv1, 4
; CHECK-NEXT: br label %loop.i
; CHECK: loop.i:
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop.i ], [ 0, %loop.o ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %idx = add nuw nsw i64 %o4, %iv3
; CHECK-NEXT: %w.gep = getelementptr inbounds double, ptr %w, i64 %idx
; CHECK-NEXT: %wv = load double, ptr %w.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %wv
; CHECK-NEXT: %z.idx = add nuw nsw i64 %idx, %iv
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: store double %prod, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i1:[0-9]+]] = mul nuw nsw i64 %iv1, 4
; CHECK-NEXT: %[[i2:[0-9]+]] = add nuw nsw i64 %iv3, %[[i1]]
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i2]]
; CHECK-NEXT: store double %wv, ptr %[[i3]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %i.cmp = icmp eq i64 %iv.next4, 4
; CHECK-NEXT: br i1 %i.cmp, label %loop.o.latch, label %loop.i
; CHECK: loop.o.latch:
; CHECK-NEXT: %o.cmp = icmp eq i64 %iv.next2, 3
; CHECK-NEXT: br i1 %o.cmp, label %loop.k.latch, label %loop.o
; CHECK: loop.k.latch:
; CHECK-NEXT: %k.cmp = icmp eq i64 %iv.next, 2
; CHECK-NEXT: br i1 %k.cmp, label %exit, label %loop.k
; CHECK: exit:
; CHECK-NEXT: store double 1.000000e+00, ptr %w, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"w'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.k.latch
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.k:
; CHECK-NEXT: %"yk.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i4:[0-9]+]] = load double, ptr %"yk.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = fadd fast double %[[i4]], %[[i16:[0-9]+]]
; CHECK-NEXT: store double %[[i5]], ptr %"yk.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop.k
; CHECK: incinvertloop.k:
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertloop.k.latch
; CHECK: invertloop.o:
; CHECK-NEXT: %[[i8:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i8]], label %invertloop.k, label %incinvertloop.o
; CHECK: incinvertloop.o:
; CHECK-NEXT: %[[i9:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK: invertloop.i:
; CHECK-NEXT: %"yk'de.0" = phi double [ %"yk'de.1", %invertloop.o.latch ], [ %[[i16]], %incinvertloop.i ]
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ 3, %invertloop.o.latch ], [ %[[i21:[0-9]+]], %incinvertloop.i ]
; CHECK-NEXT: %o4_unwrap = mul nuw nsw i64 %"iv1'ac.0", 4
; CHECK-NEXT: %idx_unwrap = add nuw nsw i64 %o4_unwrap, %"iv3'ac.0"
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %idx_unwrap, %"iv'ac.0"
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i10:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i11:[0-9]+]] = mul nuw nsw i64 %"iv1'ac.0", 4
; CHECK-NEXT: %[[i12:[0-9]+]] = add nuw nsw i64 %"iv3'ac.0", %[[i11]]
; CHECK-NEXT: %[[i13:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i12]]
; CHECK-NEXT: %[[i14:[0-9]+]] = load double, ptr %[[i13]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i15:[0-9]+]] = fmul fast double %[[i10]], %[[i14]]
; CHECK-NEXT: %[[i16]] = fadd fast double %"yk'de.0", %[[i15]]
; CHECK-NEXT: %yk.gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk.gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fmul fast double %[[i10]], %yk_unwrap
; CHECK-NEXT: %"w.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"w'", i64 %idx_unwrap
; CHECK-NEXT: %[[i18:[0-9]+]] = load double, ptr %"w.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i19:[0-9]+]] = fadd fast double %[[i18]], %[[i17]]
; CHECK-NEXT: store double %[[i19]], ptr %"w.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i20:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i20]], label %invertloop.o, label %incinvertloop.i
; CHECK: incinvertloop.i:
; CHECK-NEXT: %[[i21]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop.i
; CHECK: invertloop.o.latch:
; CHECK-NEXT: %"yk'de.1" = phi double [ 0.000000e+00, %invertloop.k.latch ], [ %[[i16]], %incinvertloop.o ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 2, %invertloop.k.latch ], [ %[[i9]], %incinvertloop.o ]
; CHECK-NEXT: br label %invertloop.i
; CHECK: invertloop.k.latch:
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 1, %exit ], [ %[[i7]], %incinvertloop.k ]
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK-NEXT: }

; CHECK-LABEL: define internal void @diffematmul_4d(
; CHECK: entry:
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull dereferenceable(96) dereferenceable_or_null(96) ptr @malloc(i64 96), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: %[[mc2:.+]] = tail call noalias nonnull dereferenceable(128) dereferenceable_or_null(128) ptr @malloc(i64 128), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.obt
; CHECK: loop.obt:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next, %loop.obt.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %obt2 = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: br label %loop.o
; CHECK: loop.o:
; CHECK-NEXT: %iv2 = phi i64 [ %iv.next3, %loop.o.latch ], [ 0, %loop.obt ]
; CHECK-NEXT: %iv.next3 = add nuw nsw i64 %iv2, 1
; CHECK-NEXT: %o4 = mul nuw nsw i64 %iv2, 4
; CHECK-NEXT: br label %loop.i
; CHECK: loop.i:
; CHECK-NEXT: %iv4 = phi i64 [ %iv.next5, %loop.i.latch ], [ 0, %loop.o ]
; CHECK-NEXT: %iv.next5 = add nuw nsw i64 %iv4, 1
; CHECK-NEXT: %w.idx = add nuw nsw i64 %o4, %iv4
; CHECK-NEXT: %w.gep = getelementptr inbounds double, ptr %w, i64 %w.idx
; CHECK-NEXT: br label %loop.ibt
; CHECK: loop.ibt:
; CHECK-NEXT: %iv6 = phi i64 [ %iv.next7, %loop.ibt ], [ 0, %loop.i ]
; CHECK-NEXT: %iv.next7 = add nuw nsw i64 %iv6, 1
; CHECK-NEXT: %bt = add nuw nsw i64 %obt2, %iv6
; CHECK-NEXT: %bt4 = mul nuw nsw i64 %bt, 4
; CHECK-NEXT: %inp.idx = add nuw nsw i64 %bt4, %iv4
; CHECK-NEXT: %inp.gep = getelementptr inbounds double, ptr %inp, i64 %inp.idx
; CHECK-NEXT: %iv = load double, ptr %inp.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %wv = load double, ptr %w.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %iv, %wv
; CHECK-NEXT: %z.row = mul nuw nsw i64 %bt, 3
; CHECK-NEXT: %z.idx = add nuw nsw i64 %z.row, %iv2
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: %z.old = load double, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %z.new = fadd fast double %z.old, %prod
; CHECK-NEXT: store double %z.new, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i1:[0-9]+]] = mul nuw nsw i64 %iv4, 2
; CHECK-NEXT: %[[i2:[0-9]+]] = add nuw nsw i64 %iv6, %[[i1]]
; CHECK-NEXT: %[[i3:[0-9]+]] = mul nuw nsw i64 %iv1, 8
; CHECK-NEXT: %[[i4:[0-9]+]] = add nuw nsw i64 %[[i2]], %[[i3]]
; CHECK-NEXT: %[[i5:[0-9]+]] = getelementptr inbounds double, ptr %[[mc2]], i64 %[[i4]]
; CHECK-NEXT: store double %iv, ptr %[[i5]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = mul nuw nsw i64 %iv2, 4
; CHECK-NEXT: %[[i7:[0-9]+]] = add nuw nsw i64 %iv4, %[[i6]]
; CHECK-NEXT: %[[i8:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i7]]
; CHECK-NEXT: store double %wv, ptr %[[i8]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %ibt.cmp = icmp eq i64 %iv.next7, 2
; CHECK-NEXT: br i1 %ibt.cmp, label %loop.i.latch, label %loop.ibt
; CHECK: loop.i.latch:
; CHECK-NEXT: %i.cmp = icmp eq i64 %iv.next5, 4
; CHECK-NEXT: br i1 %i.cmp, label %loop.o.latch, label %loop.i
; CHECK: loop.o.latch:
; CHECK-NEXT: %o.cmp = icmp eq i64 %iv.next3, 3
; CHECK-NEXT: br i1 %o.cmp, label %loop.obt.latch, label %loop.o
; CHECK: loop.obt.latch:
; CHECK-NEXT: %obt.cmp = icmp eq i64 %iv.next, 2
; CHECK-NEXT: br i1 %obt.cmp, label %exit, label %loop.obt
; CHECK: exit:
; CHECK-NEXT: store double 1.000000e+00, ptr %inp, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 1.000000e+00, ptr %w, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"w'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"inp'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.obt.latch
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc2]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.obt:
; CHECK-NEXT: %[[i9:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i9]], label %invertentry, label %incinvertloop.obt
; CHECK: incinvertloop.obt:
; CHECK-NEXT: %[[i10:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop.obt.latch
; CHECK: invertloop.o:
; CHECK-NEXT: %[[i11:[0-9]+]] = icmp eq i64 %"iv2'ac.0", 0
; CHECK-NEXT: br i1 %[[i11]], label %invertloop.obt, label %incinvertloop.o
; CHECK: incinvertloop.o:
; CHECK-NEXT: %[[i12:[0-9]+]] = add nsw i64 %"iv2'ac.0", -1
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK: invertloop.i:
; CHECK-NEXT: %[[i13:[0-9]+]] = icmp eq i64 %"iv4'ac.0", 0
; CHECK-NEXT: br i1 %[[i13]], label %invertloop.o, label %incinvertloop.i
; CHECK: incinvertloop.i:
; CHECK-NEXT: %[[i14:[0-9]+]] = add nsw i64 %"iv4'ac.0", -1
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertloop.ibt:
; CHECK-NEXT: %"iv6'ac.0" = phi i64 [ 1, %invertloop.i.latch ], [ %[[i35:[0-9]+]], %incinvertloop.ibt ]
; CHECK-NEXT: %obt2_unwrap = mul nuw nsw i64 %"iv1'ac.0", 2
; CHECK-NEXT: %bt_unwrap = add nuw nsw i64 %obt2_unwrap, %"iv6'ac.0"
; CHECK-NEXT: %z.row_unwrap = mul nuw nsw i64 %bt_unwrap, 3
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %z.row_unwrap, %"iv2'ac.0"
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i15:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i16:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fadd fast double %[[i16]], %[[i15]]
; CHECK-NEXT: store double %[[i17]], ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i18:[0-9]+]] = mul nuw nsw i64 %"iv2'ac.0", 4
; CHECK-NEXT: %[[i19:[0-9]+]] = add nuw nsw i64 %"iv4'ac.0", %[[i18]]
; CHECK-NEXT: %[[i20:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i19]]
; CHECK-NEXT: %[[i21:[0-9]+]] = load double, ptr %[[i20]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i22:[0-9]+]] = fmul fast double %[[i15]], %[[i21]]
; CHECK-NEXT: %[[i23:[0-9]+]] = mul nuw nsw i64 %"iv4'ac.0", 2
; CHECK-NEXT: %[[i24:[0-9]+]] = add nuw nsw i64 %"iv6'ac.0", %[[i23]]
; CHECK-NEXT: %[[i25:[0-9]+]] = mul nuw nsw i64 %"iv1'ac.0", 8
; CHECK-NEXT: %[[i26:[0-9]+]] = add nuw nsw i64 %[[i24]], %[[i25]]
; CHECK-NEXT: %[[i27:[0-9]+]] = getelementptr inbounds double, ptr %[[mc2]], i64 %[[i26]]
; CHECK-NEXT: %[[i28:[0-9]+]] = load double, ptr %[[i27]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i29:[0-9]+]] = fmul fast double %[[i15]], %[[i28]]
; CHECK-NEXT: %o4_unwrap = mul nuw nsw i64 %"iv2'ac.0", 4
; CHECK-NEXT: %w.idx_unwrap = add nuw nsw i64 %o4_unwrap, %"iv4'ac.0"
; CHECK-NEXT: %"w.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"w'", i64 %w.idx_unwrap
; CHECK-NEXT: %[[i30:[0-9]+]] = load double, ptr %"w.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i31:[0-9]+]] = fadd fast double %[[i30]], %[[i29]]
; CHECK-NEXT: store double %[[i31]], ptr %"w.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %bt4_unwrap = mul nuw nsw i64 %bt_unwrap, 4
; CHECK-NEXT: %inp.idx_unwrap = add nuw nsw i64 %bt4_unwrap, %"iv4'ac.0"
; CHECK-NEXT: %"inp.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"inp'", i64 %inp.idx_unwrap
; CHECK-NEXT: %[[i32:[0-9]+]] = load double, ptr %"inp.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i33:[0-9]+]] = fadd fast double %[[i32]], %[[i22]]
; CHECK-NEXT: store double %[[i33]], ptr %"inp.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i34:[0-9]+]] = icmp eq i64 %"iv6'ac.0", 0
; CHECK-NEXT: br i1 %[[i34]], label %invertloop.i, label %incinvertloop.ibt
; CHECK: incinvertloop.ibt:
; CHECK-NEXT: %[[i35]] = add nsw i64 %"iv6'ac.0", -1
; CHECK-NEXT: br label %invertloop.ibt
; CHECK: invertloop.i.latch:
; CHECK-NEXT: %"iv4'ac.0" = phi i64 [ 3, %invertloop.o.latch ], [ %[[i14]], %incinvertloop.i ]
; CHECK-NEXT: br label %invertloop.ibt
; CHECK: invertloop.o.latch:
; CHECK-NEXT: %"iv2'ac.0" = phi i64 [ 2, %invertloop.obt.latch ], [ %[[i12]], %incinvertloop.o ]
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertloop.obt.latch:
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 1, %exit ], [ %[[i10]], %incinvertloop.obt ]
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK-NEXT: }

; CHECK-LABEL: define internal void @diffetwo_omitted(
; CHECK: entry:
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull dereferenceable(96) dereferenceable_or_null(96) ptr @malloc(i64 96), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.o1
; CHECK: loop.o1:
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %loop.o1.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: br label %loop.i
; CHECK: loop.i:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop.i.latch ], [ 0, %loop.o1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %i4 = mul nuw nsw i64 %iv1, 4
; CHECK-NEXT: br label %loop.o2
; CHECK: loop.o2:
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop.o2.latch ], [ 0, %loop.i ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %y.idx = add nuw nsw i64 %iv, %iv3
; CHECK-NEXT: %y.gep = getelementptr inbounds double, ptr %y, i64 %y.idx
; CHECK-NEXT: %yv = load double, ptr %y.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop.j
; CHECK: loop.j:
; CHECK-NEXT: %iv5 = phi i64 [ %iv.next6, %loop.j ], [ 0, %loop.o2 ]
; CHECK-NEXT: %iv.next6 = add nuw nsw i64 %iv5, 1
; CHECK-NEXT: %x.idx = add nuw nsw i64 %i4, %iv5
; CHECK-NEXT: %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
; CHECK-NEXT: %xv = load double, ptr %x.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yv, %xv
; CHECK-NEXT: %z.idx = add nuw nsw i64 %x.idx, %y.idx
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: store double %prod, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i1:[0-9]+]] = mul nuw nsw i64 %iv1, 4
; CHECK-NEXT: %[[i2:[0-9]+]] = add nuw nsw i64 %iv5, %[[i1]]
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i2]]
; CHECK-NEXT: store double %xv, ptr %[[i3]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %j.cmp = icmp eq i64 %iv.next6, 4
; CHECK-NEXT: br i1 %j.cmp, label %loop.o2.latch, label %loop.j
; CHECK: loop.o2.latch:
; CHECK-NEXT: %o2.cmp = icmp eq i64 %iv.next4, 5
; CHECK-NEXT: br i1 %o2.cmp, label %loop.i.latch, label %loop.o2
; CHECK: loop.i.latch:
; CHECK-NEXT: %i.cmp = icmp eq i64 %iv.next2, 3
; CHECK-NEXT: br i1 %i.cmp, label %loop.o1.latch, label %loop.i
; CHECK: loop.o1.latch:
; CHECK-NEXT: %o1.cmp = icmp eq i64 %iv.next, 2
; CHECK-NEXT: br i1 %o1.cmp, label %exit, label %loop.o1
; CHECK: exit:
; CHECK-NEXT: store double 1.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.o1.latch
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.o1:
; CHECK-NEXT: %[[i4:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i4]], label %invertentry, label %incinvertloop.o1
; CHECK: incinvertloop.o1:
; CHECK-NEXT: %[[i5:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertloop.o1.latch
; CHECK: invertloop.i:
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertloop.o1, label %incinvertloop.i
; CHECK: incinvertloop.i:
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertloop.o2:
; CHECK-NEXT: %y.idx_unwrap = add nuw nsw i64 %"iv'ac.0", %"iv3'ac.0"
; CHECK-NEXT: %"y.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %y.idx_unwrap
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fadd fast double %[[i8]], %[[i18:[0-9]+]]
; CHECK-NEXT: store double %[[i9]], ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i10:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i10]], label %invertloop.i, label %incinvertloop.o2
; CHECK: incinvertloop.o2:
; CHECK-NEXT: %[[i11:[0-9]+]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop.o2.latch
; CHECK: invertloop.j:
; CHECK-NEXT: %"yv'de.0" = phi double [ 0.000000e+00, %invertloop.o2.latch ], [ %[[i18]], %incinvertloop.j ]
; CHECK-NEXT: %"iv5'ac.0" = phi i64 [ 3, %invertloop.o2.latch ], [ %[[i23:[0-9]+]], %incinvertloop.j ]
; CHECK-NEXT: %i4_unwrap = mul nuw nsw i64 %"iv1'ac.0", 4
; CHECK-NEXT: %x.idx_unwrap = add nuw nsw i64 %i4_unwrap, %"iv5'ac.0"
; CHECK-NEXT: %y.idx_unwrap1 = add nuw nsw i64 %"iv'ac.0", %"iv3'ac.0"
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %x.idx_unwrap, %y.idx_unwrap1
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = mul nuw nsw i64 %"iv1'ac.0", 4
; CHECK-NEXT: %[[i14:[0-9]+]] = add nuw nsw i64 %"iv5'ac.0", %[[i13]]
; CHECK-NEXT: %[[i15:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i14]]
; CHECK-NEXT: %[[i16:[0-9]+]] = load double, ptr %[[i15]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fmul fast double %[[i12]], %[[i16]]
; CHECK-NEXT: %[[i18]] = fadd fast double %"yv'de.0", %[[i17]]
; CHECK-NEXT: %y.gep_unwrap = getelementptr inbounds double, ptr %y, i64 %y.idx_unwrap1
; CHECK-NEXT: %yv_unwrap = load double, ptr %y.gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i19:[0-9]+]] = fmul fast double %[[i12]], %yv_unwrap
; CHECK-NEXT: %"x.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %x.idx_unwrap
; CHECK-NEXT: %[[i20:[0-9]+]] = load double, ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i21:[0-9]+]] = fadd fast double %[[i20]], %[[i19]]
; CHECK-NEXT: store double %[[i21]], ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i22:[0-9]+]] = icmp eq i64 %"iv5'ac.0", 0
; CHECK-NEXT: br i1 %[[i22]], label %invertloop.o2, label %incinvertloop.j
; CHECK: incinvertloop.j:
; CHECK-NEXT: %[[i23]] = add nsw i64 %"iv5'ac.0", -1
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.o2.latch:
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ 4, %invertloop.i.latch ], [ %[[i11]], %incinvertloop.o2 ]
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.i.latch:
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 2, %invertloop.o1.latch ], [ %[[i7]], %incinvertloop.i ]
; CHECK-NEXT: br label %invertloop.o2.latch
; CHECK: invertloop.o1.latch:
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 1, %exit ], [ %[[i5]], %incinvertloop.o1 ]
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK-NEXT: }

; CHECK-LABEL: define internal void @diffemixed_guarded_subloop(
; CHECK: entry:
; CHECK-NEXT: %[[i1:[0-9]+]] = add i64 %m, -1
; CHECK-NEXT: %[[i2:[0-9]+]] = icmp slt i64 %m, 0
; CHECK-NEXT: %[[i3:[0-9]+]] = select i1 %[[i2]], i64 0, i64 %m
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[i3]], 8
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.k
; CHECK: loop.k:
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %loop.k.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %guard = icmp sgt i64 %m, 0
; CHECK-NEXT: br i1 %guard, label %loop.j, label %loop.k.latch
; CHECK: loop.j:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop.j.latch ], [ 0, %loop.k ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %j2 = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: %x.gep = getelementptr inbounds double, ptr %x, i64 %j2
; CHECK-NEXT: br label %loop.p
; CHECK: loop.p:
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop.p ], [ 0, %loop.j ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %xv = load double, ptr %x.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %y.gep = getelementptr inbounds double, ptr %y, i64 %iv3
; CHECK-NEXT: %yv = load double, ptr %y.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yv, %xv
; CHECK-NEXT: %z.idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: store double %prod, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i4:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %iv1
; CHECK-NEXT: store double %xv, ptr %[[i4]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %p.cmp = icmp eq i64 %iv.next4, 3
; CHECK-NEXT: br i1 %p.cmp, label %loop.j.latch, label %loop.p
; CHECK: loop.j.latch:
; CHECK-NEXT: %j.cmp = icmp eq i64 %iv.next2, %m
; CHECK-NEXT: br i1 %j.cmp, label %loop.k.latch, label %loop.j
; CHECK: loop.k.latch:
; CHECK-NEXT: %k.cmp = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %k.cmp, label %exit, label %loop.k
; CHECK: exit:
; CHECK-NEXT: store double 1.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.k.latch
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.k:
; CHECK-NEXT: %"yv'de.0" = phi double [ %"yv'de.3", %invertloop.k.latch ], [ 0.000000e+00, %invertloop.j ]
; CHECK-NEXT: %"xv'de.0" = phi double [ %"xv'de.3", %invertloop.k.latch ], [ 0.000000e+00, %invertloop.j ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.3", %invertloop.k.latch ], [ 0.000000e+00, %invertloop.j ]
; CHECK-NEXT: %[[i5:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i5]], label %invertentry, label %incinvertloop.k
; CHECK: incinvertloop.k:
; CHECK-NEXT: %[[i6:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertloop.k.latch
; CHECK: invertloop.j:
; CHECK-NEXT: %[[i7:[0-9]+]] = icmp eq i64 %"iv1'ac.1", 0
; CHECK-NEXT: br i1 %[[i7]], label %invertloop.k, label %incinvertloop.j
; CHECK: incinvertloop.j:
; CHECK-NEXT: %[[i8:[0-9]+]] = add nsw i64 %"iv1'ac.1", -1
; CHECK-NEXT: br label %invertloop.j.latch
; CHECK: invertloop.p:
; CHECK-NEXT: %"yv'de.1" = phi double [ %"yv'de.2", %invertloop.j.latch ], [ 0.000000e+00, %incinvertloop.p ]
; CHECK-NEXT: %"xv'de.1" = phi double [ %"xv'de.2", %invertloop.j.latch ], [ 0.000000e+00, %incinvertloop.p ]
; CHECK-NEXT: %"prod'de.1" = phi double [ %"prod'de.2", %invertloop.j.latch ], [ 0.000000e+00, %incinvertloop.p ]
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ 2, %invertloop.j.latch ], [ %[[i22:[0-9]+]], %incinvertloop.p ]
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %"iv1'ac.1", %"iv'ac.0"
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i9:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i10:[0-9]+]] = fadd fast double %"prod'de.1", %[[i9]]
; CHECK-NEXT: %[[i11:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %"iv1'ac.1"
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %[[i11]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = fmul fast double %[[i10]], %[[i12]]
; CHECK-NEXT: %[[i14:[0-9]+]] = fadd fast double %"yv'de.1", %[[i13]]
; CHECK-NEXT: %y.gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv3'ac.0"
; CHECK-NEXT: %yv_unwrap = load double, ptr %y.gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i15:[0-9]+]] = fmul fast double %[[i10]], %yv_unwrap
; CHECK-NEXT: %[[i16:[0-9]+]] = fadd fast double %"xv'de.1", %[[i15]]
; CHECK-NEXT: %"y.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv3'ac.0"
; CHECK-NEXT: %[[i17:[0-9]+]] = load double, ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i18:[0-9]+]] = fadd fast double %[[i17]], %[[i14]]
; CHECK-NEXT: store double %[[i18]], ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %j2_unwrap = mul nuw nsw i64 %"iv1'ac.1", 2
; CHECK-NEXT: %"x.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %j2_unwrap
; CHECK-NEXT: %[[i19:[0-9]+]] = load double, ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i20:[0-9]+]] = fadd fast double %[[i19]], %[[i16]]
; CHECK-NEXT: store double %[[i20]], ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i21:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i21]], label %invertloop.j, label %incinvertloop.p
; CHECK: incinvertloop.p:
; CHECK-NEXT: %[[i22]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop.p
; CHECK: invertloop.j.latch:
; CHECK-NEXT: %"yv'de.2" = phi double [ 0.000000e+00, %incinvertloop.j ], [ %"yv'de.3", %invertloop.k.latch ]
; CHECK-NEXT: %"xv'de.2" = phi double [ 0.000000e+00, %incinvertloop.j ], [ %"xv'de.3", %invertloop.k.latch ]
; CHECK-NEXT: %"prod'de.2" = phi double [ 0.000000e+00, %incinvertloop.j ], [ %"prod'de.3", %invertloop.k.latch ]
; CHECK-NEXT: %"iv1'ac.1" = phi i64 [ %[[i8]], %incinvertloop.j ], [ %[[i1]], %invertloop.k.latch ]
; CHECK-NEXT: br label %invertloop.p
; CHECK: invertloop.k.latch:
; CHECK-NEXT: %"yv'de.3" = phi double [ 0.000000e+00, %exit ], [ %"yv'de.0", %incinvertloop.k ]
; CHECK-NEXT: %"xv'de.3" = phi double [ 0.000000e+00, %exit ], [ %"xv'de.0", %incinvertloop.k ]
; CHECK-NEXT: %"prod'de.3" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop.k ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i6]], %incinvertloop.k ]
; CHECK-NEXT: %guard_unwrap = icmp sgt i64 %m, 0
; CHECK-NEXT: br i1 %guard_unwrap, label %invertloop.j.latch, label %invertloop.k
; CHECK-NEXT: }

; CHECK-LABEL: define internal void @diffetri_outer_mid_inv(
; CHECK: entry:
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.i
; CHECK: loop.i:
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %loop.i.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %i4 = mul nuw nsw i64 %iv, 4
; CHECK-NEXT: %_unwrap1 = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %_unwrap_unwrap = shl nuw nsw i64 %iv, 5
; CHECK-NEXT: %[[srcgep:.+]] = getelementptr i8, ptr %x, i64 %_unwrap_unwrap
; CHECK-NEXT: %[[i1:[0-9]+]] = getelementptr inbounds ptr, ptr %[[mc1]], i64 %iv
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %_unwrap1, 8
; CHECK-NEXT: %[[mc2:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: store ptr %[[mc2]], ptr %[[i1]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i2:[0-9]+]] = getelementptr inbounds ptr, ptr %[[mc1]], i64 %iv
; CHECK-NEXT: %[[i3:[0-9]+]] = load ptr, ptr %[[i2]], align 8, !dereferenceable !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i4:[0-9]+]] = mul nuw nsw i64 8, %_unwrap1
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %[[i3]], ptr nonnull align 8 %[[srcgep]], i64 %[[i4]], i1 false)
; CHECK-NEXT: br label %loop.o
; CHECK: loop.o:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop.o.latch ], [ 0, %loop.i ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %y.gep = getelementptr inbounds double, ptr %y, i64 %iv1
; CHECK-NEXT: %yv = load double, ptr %y.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop.j
; CHECK: loop.j:
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop.j ], [ 0, %loop.o ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %x.idx = add nuw nsw i64 %i4, %iv3
; CHECK-NEXT: %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
; CHECK-NEXT: %xv = load double, ptr %x.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yv, %xv
; CHECK-NEXT: %z.idx = add nuw nsw i64 %x.idx, %iv1
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: store double %prod, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %j.cmp = icmp eq i64 %iv.next4, %iv.next
; CHECK-NEXT: br i1 %j.cmp, label %loop.o.latch, label %loop.j
; CHECK: loop.o.latch:
; CHECK-NEXT: %o.cmp = icmp eq i64 %iv.next2, 3
; CHECK-NEXT: br i1 %o.cmp, label %loop.i.latch, label %loop.o
; CHECK: loop.i.latch:
; CHECK-NEXT: %i.cmp = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %i.cmp, label %exit, label %loop.i
; CHECK: exit:
; CHECK-NEXT: store double 1.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.i:
; CHECK-NEXT: %[[i5:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: %_unwrap6 = getelementptr inbounds ptr, ptr %[[mc1]], i64 %"iv'ac.0"
; CHECK-NEXT: %forfree7 = load ptr, ptr %_unwrap6, align 8, !dereferenceable !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: tail call void @free(ptr nonnull %forfree7), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: br i1 %[[i5]], label %invertentry, label %incinvertloop.i
; CHECK: incinvertloop.i:
; CHECK-NEXT: %[[i6:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertloop.o:
; CHECK-NEXT: %"y.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i7:[0-9]+]] = load double, ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i8:[0-9]+]] = fadd fast double %[[i7]], %[[i17:[0-9]+]]
; CHECK-NEXT: store double %[[i8]], ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i9]], label %invertloop.i, label %incinvertloop.o
; CHECK: incinvertloop.o:
; CHECK-NEXT: %[[i10:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK: invertloop.j:
; CHECK-NEXT: %"yv'de.0" = phi double [ 0.000000e+00, %invertloop.o.latch ], [ %[[i17]], %incinvertloop.j ]
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ %"iv'ac.0", %invertloop.o.latch ], [ %[[i22:[0-9]+]], %incinvertloop.j ]
; CHECK-NEXT: %i4_unwrap = mul nuw nsw i64 %"iv'ac.0", 4
; CHECK-NEXT: %x.idx_unwrap = add nuw nsw i64 %i4_unwrap, %"iv3'ac.0"
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %x.idx_unwrap, %"iv1'ac.0"
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i11:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i12:[0-9]+]] = getelementptr inbounds ptr, ptr %[[mc1]], i64 %"iv'ac.0"
; CHECK-NEXT: %[[i13:[0-9]+]] = load ptr, ptr %[[i12]], align 8, !dereferenceable !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = getelementptr inbounds double, ptr %[[i13]], i64 %"iv3'ac.0"
; CHECK-NEXT: %[[i15:[0-9]+]] = load double, ptr %[[i14]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i16:[0-9]+]] = fmul fast double %[[i11]], %[[i15]]
; CHECK-NEXT: %[[i17]] = fadd fast double %"yv'de.0", %[[i16]]
; CHECK-NEXT: %y.gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv1'ac.0"
; CHECK-NEXT: %yv_unwrap = load double, ptr %y.gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i18:[0-9]+]] = fmul fast double %[[i11]], %yv_unwrap
; CHECK-NEXT: %"x.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %x.idx_unwrap
; CHECK-NEXT: %[[i19:[0-9]+]] = load double, ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i20:[0-9]+]] = fadd fast double %[[i19]], %[[i18]]
; CHECK-NEXT: store double %[[i20]], ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i21:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i21]], label %invertloop.o, label %incinvertloop.j
; CHECK: incinvertloop.j:
; CHECK-NEXT: %[[i22]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.o.latch:
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 2, %invertloop.i.latch ], [ %[[i10]], %incinvertloop.o ]
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.i.latch:
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i6]], %incinvertloop.i ]
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK-NEXT: }

; CHECK-LABEL: define internal void @diffetri_nonaffine(
; CHECK: entry:
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.i
; CHECK: loop.i:
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %loop.i.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %i16 = mul nuw nsw i64 %iv, 16
; CHECK-NEXT: %[[i1:[0-9]+]] = add nsw i64 %iv, 1
; CHECK-NEXT: %[[i2:[0-9]+]] = getelementptr inbounds ptr, ptr %[[mc1]], i64 %iv
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[i1]], 8
; CHECK-NEXT: %[[mc2:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: store ptr %[[mc2]], ptr %[[i2]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop.o
; CHECK: loop.o:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop.o.latch ], [ 0, %loop.i ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %y.gep = getelementptr inbounds double, ptr %y, i64 %iv1
; CHECK-NEXT: %yv = load double, ptr %y.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop.j
; CHECK: loop.j:
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop.j ], [ 0, %loop.o ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %jj = mul nuw nsw i64 %iv3, %iv3
; CHECK-NEXT: %x.idx = add nuw nsw i64 %i16, %jj
; CHECK-NEXT: %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
; CHECK-NEXT: %xv = load double, ptr %x.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yv, %xv
; CHECK-NEXT: %z.idx = add nuw nsw i64 %x.idx, %iv1
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: store double %prod, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds ptr, ptr %[[mc1]], i64 %iv
; CHECK-NEXT: %[[i4:[0-9]+]] = load ptr, ptr %[[i3]], align 8, !dereferenceable !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = getelementptr inbounds double, ptr %[[i4]], i64 %iv3
; CHECK-NEXT: store double %xv, ptr %[[i5]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %j.cmp = icmp eq i64 %iv.next4, %iv.next
; CHECK-NEXT: br i1 %j.cmp, label %loop.o.latch, label %loop.j
; CHECK: loop.o.latch:
; CHECK-NEXT: %o.cmp = icmp eq i64 %iv.next2, 3
; CHECK-NEXT: br i1 %o.cmp, label %loop.i.latch, label %loop.o
; CHECK: loop.i.latch:
; CHECK-NEXT: %i.cmp = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %i.cmp, label %exit, label %loop.i
; CHECK: exit:
; CHECK-NEXT: store double 1.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.i:
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: %_unwrap4 = getelementptr inbounds ptr, ptr %[[mc1]], i64 %"iv'ac.0"
; CHECK-NEXT: %forfree5 = load ptr, ptr %_unwrap4, align 8, !dereferenceable !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: tail call void @free(ptr nonnull %forfree5), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop.i
; CHECK: incinvertloop.i:
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertloop.o:
; CHECK-NEXT: %"y.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fadd fast double %[[i8]], %[[i18:[0-9]+]]
; CHECK-NEXT: store double %[[i9]], ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i10:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i10]], label %invertloop.i, label %incinvertloop.o
; CHECK: incinvertloop.o:
; CHECK-NEXT: %[[i11:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK: invertloop.j:
; CHECK-NEXT: %"yv'de.0" = phi double [ 0.000000e+00, %invertloop.o.latch ], [ %[[i18]], %incinvertloop.j ]
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ %"iv'ac.0", %invertloop.o.latch ], [ %[[i23:[0-9]+]], %incinvertloop.j ]
; CHECK-NEXT: %i16_unwrap = mul nuw nsw i64 %"iv'ac.0", 16
; CHECK-NEXT: %jj_unwrap = mul nuw nsw i64 %"iv3'ac.0", %"iv3'ac.0"
; CHECK-NEXT: %x.idx_unwrap = add nuw nsw i64 %i16_unwrap, %jj_unwrap
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %x.idx_unwrap, %"iv1'ac.0"
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = getelementptr inbounds ptr, ptr %[[mc1]], i64 %"iv'ac.0"
; CHECK-NEXT: %[[i14:[0-9]+]] = load ptr, ptr %[[i13]], align 8, !dereferenceable !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i15:[0-9]+]] = getelementptr inbounds double, ptr %[[i14]], i64 %"iv3'ac.0"
; CHECK-NEXT: %[[i16:[0-9]+]] = load double, ptr %[[i15]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fmul fast double %[[i12]], %[[i16]]
; CHECK-NEXT: %[[i18]] = fadd fast double %"yv'de.0", %[[i17]]
; CHECK-NEXT: %y.gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv1'ac.0"
; CHECK-NEXT: %yv_unwrap = load double, ptr %y.gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i19:[0-9]+]] = fmul fast double %[[i12]], %yv_unwrap
; CHECK-NEXT: %"x.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %x.idx_unwrap
; CHECK-NEXT: %[[i20:[0-9]+]] = load double, ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i21:[0-9]+]] = fadd fast double %[[i20]], %[[i19]]
; CHECK-NEXT: store double %[[i21]], ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i22:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i22]], label %invertloop.o, label %incinvertloop.j
; CHECK: incinvertloop.j:
; CHECK-NEXT: %[[i23]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.o.latch:
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 2, %invertloop.i.latch ], [ %[[i11]], %incinvertloop.o ]
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.i.latch:
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i7]], %incinvertloop.i ]
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK-NEXT: }

; CHECK-LABEL: define internal void @diffewritten_in_middle(
; CHECK: entry:
; CHECK-NEXT: %[[mc1:.+]] = tail call noalias nonnull dereferenceable(192) dereferenceable_or_null(192) ptr @malloc(i64 192), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop.i
; CHECK: loop.i:
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %loop.i.latch ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %i4 = mul nuw nsw i64 %iv, 4
; CHECK-NEXT: br label %loop.o
; CHECK: loop.o:
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop.o.latch ], [ 0, %loop.i ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %y.gep = getelementptr inbounds double, ptr %y, i64 %iv1
; CHECK-NEXT: %yv = load double, ptr %y.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop.j
; CHECK: loop.j:
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop.j ], [ 0, %loop.o ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %x.idx = add nuw nsw i64 %i4, %iv3
; CHECK-NEXT: %x.gep = getelementptr inbounds double, ptr %x, i64 %x.idx
; CHECK-NEXT: %xv = load double, ptr %x.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yv, %xv
; CHECK-NEXT: %z.idx = add nuw nsw i64 %x.idx, %iv1
; CHECK-NEXT: %z.gep = getelementptr inbounds double, ptr %z, i64 %z.idx
; CHECK-NEXT: store double %prod, ptr %z.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i1:[0-9]+]] = mul nuw nsw i64 %iv1, 4
; CHECK-NEXT: %[[i2:[0-9]+]] = add nuw nsw i64 %iv3, %[[i1]]
; CHECK-NEXT: %[[i3:[0-9]+]] = mul nuw nsw i64 %iv, 12
; CHECK-NEXT: %[[i4:[0-9]+]] = add nuw nsw i64 %[[i2]], %[[i3]]
; CHECK-NEXT: %[[i5:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i4]]
; CHECK-NEXT: store double %xv, ptr %[[i5]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %j.cmp = icmp eq i64 %iv.next4, 4
; CHECK-NEXT: br i1 %j.cmp, label %loop.o.latch, label %loop.j
; CHECK: loop.o.latch:
; CHECK-NEXT: %w.gep = getelementptr inbounds double, ptr %x, i64 %iv1
; CHECK-NEXT: store double %yv, ptr %w.gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %o.cmp = icmp eq i64 %iv.next2, 3
; CHECK-NEXT: br i1 %o.cmp, label %loop.i.latch, label %loop.o
; CHECK: loop.i.latch:
; CHECK-NEXT: %i.cmp = icmp eq i64 %iv.next, 2
; CHECK-NEXT: br i1 %i.cmp, label %invertloop.i.latch, label %loop.i
; CHECK: invertentry:
; CHECK-NEXT: tail call void @free(ptr nonnull %[[mc1]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop.i:
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop.i
; CHECK: incinvertloop.i:
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertloop.i.latch
; CHECK: invertloop.o:
; CHECK-NEXT: %"y.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fadd fast double %[[i8]], %[[i20:[0-9]+]]
; CHECK-NEXT: store double %[[i9]], ptr %"y.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i10:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i10]], label %invertloop.i, label %incinvertloop.o
; CHECK: incinvertloop.o:
; CHECK-NEXT: %[[i11:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK: invertloop.j:
; CHECK-NEXT: %"yv'de.0" = phi double [ %[[i26:[0-9]+]], %invertloop.o.latch ], [ %[[i20]], %incinvertloop.j ]
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ 3, %invertloop.o.latch ], [ %[[i25:[0-9]+]], %incinvertloop.j ]
; CHECK-NEXT: %i4_unwrap = mul nuw nsw i64 %"iv'ac.0", 4
; CHECK-NEXT: %x.idx_unwrap = add nuw nsw i64 %i4_unwrap, %"iv3'ac.0"
; CHECK-NEXT: %z.idx_unwrap = add nuw nsw i64 %x.idx_unwrap, %"iv1'ac.0"
; CHECK-NEXT: %"z.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %z.idx_unwrap
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = mul nuw nsw i64 %"iv1'ac.0", 4
; CHECK-NEXT: %[[i14:[0-9]+]] = add nuw nsw i64 %"iv3'ac.0", %[[i13]]
; CHECK-NEXT: %[[i15:[0-9]+]] = mul nuw nsw i64 %"iv'ac.0", 12
; CHECK-NEXT: %[[i16:[0-9]+]] = add nuw nsw i64 %[[i14]], %[[i15]]
; CHECK-NEXT: %[[i17:[0-9]+]] = getelementptr inbounds double, ptr %[[mc1]], i64 %[[i16]]
; CHECK-NEXT: %[[i18:[0-9]+]] = load double, ptr %[[i17]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i19:[0-9]+]] = fmul fast double %[[i12]], %[[i18]]
; CHECK-NEXT: %[[i20]] = fadd fast double %"yv'de.0", %[[i19]]
; CHECK-NEXT: %y.gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv1'ac.0"
; CHECK-NEXT: %yv_unwrap = load double, ptr %y.gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i21:[0-9]+]] = fmul fast double %[[i12]], %yv_unwrap
; CHECK-NEXT: %"x.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %x.idx_unwrap
; CHECK-NEXT: %[[i22:[0-9]+]] = load double, ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i23:[0-9]+]] = fadd fast double %[[i22]], %[[i21]]
; CHECK-NEXT: store double %[[i23]], ptr %"x.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i24:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i24]], label %invertloop.o, label %incinvertloop.j
; CHECK: incinvertloop.j:
; CHECK-NEXT: %[[i25]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.o.latch:
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 2, %invertloop.i.latch ], [ %[[i11]], %incinvertloop.o ]
; CHECK-NEXT: %"w.gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i26]] = load double, ptr %"w.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"w.gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop.j
; CHECK: invertloop.i.latch:
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ %[[i7]], %incinvertloop.i ], [ 1, %loop.i.latch ]
; CHECK-NEXT: br label %invertloop.o.latch
; CHECK-NEXT: }

; DISABLED-LABEL: define internal void @diffematmul_w(
; DISABLED: @malloc(i64 192)
; DISABLED-LABEL: define internal void @diffematmul_4d(
; DISABLED: @malloc(i64 384)
; DISABLED: @malloc(i64 384)
; DISABLED-LABEL: define internal void @diffetwo_omitted(
; DISABLED: @malloc(i64 960)
; DISABLED-LABEL: define internal void @diffemixed_guarded_subloop(
; DISABLED: mul nuw nsw i64 3, %{{.+}}
; DISABLED-NEXT: mul nuw nsw i64 %{{.+}}, 4
; DISABLED-LABEL: define internal void @diffetri_outer_mid_inv(
; DISABLED: @malloc(i64 96)
; DISABLED-LABEL: define internal void @diffetri_nonaffine(
; DISABLED: @malloc(i64 96)
; DISABLED-LABEL: define internal void @diffewritten_in_middle(
; DISABLED: @malloc(i64 192)
