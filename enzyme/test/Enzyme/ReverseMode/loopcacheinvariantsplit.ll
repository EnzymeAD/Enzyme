; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-loop-invariant-cache=0 -S | FileCheck %s --check-prefix=DISABLED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | %lli -; fi

declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)
declare void @__enzyme_fwdsplit(ptr, ...)
declare double @llvm.fabs.f64(double)

; 1. Split-mode 3-loop matmul (BT=3, OC=5, C=4):
;    inp[bt, i] omits o -> 3*4*8 = 96 bytes (not 480)
;    weight[o, i] omits bt -> 5*4*8 = 160 bytes (not 480)
define void @matmul_split(ptr noalias %out, ptr noalias %inp, ptr noalias %weight) {
entry:
  br label %loop.bt

loop.bt:
  %bt = phi i64 [ 0, %entry ], [ %bt.next, %loop.bt.latch ]
  %bt.c = mul nuw nsw i64 %bt, 4
  %bt.oc = mul nuw nsw i64 %bt, 5
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.bt ], [ %o.next, %loop.o.latch ]
  %o.c = mul nuw nsw i64 %o, 4
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %loop.o ], [ %i.next, %loop.i ]
  %acc = phi double [ 0.0, %loop.o ], [ %acc.next, %loop.i ]
  %inp.idx = add nuw nsw i64 %bt.c, %i
  %inp.ptr = getelementptr inbounds double, ptr %inp, i64 %inp.idx
  %inp.val = load double, ptr %inp.ptr, align 8
  %w.idx = add nuw nsw i64 %o.c, %i
  %w.ptr = getelementptr inbounds double, ptr %weight, i64 %w.idx
  %w.val = load double, ptr %w.ptr, align 8
  %prod = fmul double %inp.val, %w.val
  %acc.next = fadd double %acc, %prod
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 4
  br i1 %i.cmp, label %loop.o.latch, label %loop.i

loop.o.latch:
  %out.idx = add nuw nsw i64 %bt.oc, %o
  %out.ptr = getelementptr inbounds double, ptr %out, i64 %out.idx
  store double %acc.next, ptr %out.ptr, align 8
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 5
  br i1 %o.cmp, label %loop.bt.latch, label %loop.o

loop.bt.latch:
  %bt.next = add nuw nsw i64 %bt, 1
  %bt.cmp = icmp eq i64 %bt.next, 3
  br i1 %bt.cmp, label %exit, label %loop.bt

exit:
  ret void
}

; 2. Split-mode 4-loop tiled matmul (obt=2, o=3, i=4, ibt=2):
;    inp[(obt*2 + ibt)*4 + i] omits middle o -> 2*4*2*8 = 128 bytes (not 384)
;    weight[o*4 + i] omits both outer obt and inner ibt -> 3*4*8 = 96 bytes (not 384)
define void @matmul_4d_split(ptr noalias %out, ptr noalias %inp, ptr noalias %weight) {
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
  %w.ptr = getelementptr inbounds double, ptr %weight, i64 %w.idx
  br label %loop.ibt

loop.ibt:
  %ibt = phi i64 [ 0, %loop.i ], [ %ibt.next, %loop.ibt ]
  %bt = add nuw nsw i64 %obt2, %ibt
  %bt4 = mul nuw nsw i64 %bt, 4
  %inp.idx = add nuw nsw i64 %bt4, %i
  %inp.ptr = getelementptr inbounds double, ptr %inp, i64 %inp.idx
  %iv = load double, ptr %inp.ptr, align 8
  %wv = load double, ptr %w.ptr, align 8
  %prod = fmul double %iv, %wv
  %out.row = mul nuw nsw i64 %bt, 3
  %out.idx = add nuw nsw i64 %out.row, %o
  %out.ptr = getelementptr inbounds double, ptr %out, i64 %out.idx
  %old = load double, ptr %out.ptr, align 8
  %new = fadd double %old, %prod
  store double %new, ptr %out.ptr, align 8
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
  ret void
}

; 3. Split-mode triangular attention scores (T=4, H=3):
;    q[t, h] omits t2 -> flat 4*3*8 = 96 bytes (collapsing 2-chunk cache)
;    k[t2, h] depends on t2 whose bound depends on t -> stays 2-chunk (32 + dynamic)
define void @triangular_attn_split(ptr noalias %out, ptr noalias %q, ptr noalias %k) {
entry:
  br label %loop.t

loop.t:
  %t = phi i64 [ 0, %entry ], [ %t.next, %loop.t.latch ]
  %t.h = mul nuw nsw i64 %t, 3
  %t.T = mul nuw nsw i64 %t, 4
  %t.lim = add nuw nsw i64 %t, 1
  br label %loop.t2

loop.t2:
  %t2 = phi i64 [ 0, %loop.t ], [ %t2.next, %loop.t2.latch ]
  %t2.h = mul nuw nsw i64 %t2, 3
  br label %loop.h

loop.h:
  %h = phi i64 [ 0, %loop.t2 ], [ %h.next, %loop.h ]
  %acc = phi double [ 0.0, %loop.t2 ], [ %acc.next, %loop.h ]
  %q.idx = add nuw nsw i64 %t.h, %h
  %q.ptr = getelementptr inbounds double, ptr %q, i64 %q.idx
  %q.val = load double, ptr %q.ptr, align 8
  %k.idx = add nuw nsw i64 %t2.h, %h
  %k.ptr = getelementptr inbounds double, ptr %k, i64 %k.idx
  %k.val = load double, ptr %k.ptr, align 8
  %prod = fmul double %q.val, %k.val
  %acc.next = fadd double %acc, %prod
  %h.next = add nuw nsw i64 %h, 1
  %h.cmp = icmp eq i64 %h.next, 3
  br i1 %h.cmp, label %loop.t2.latch, label %loop.h

loop.t2.latch:
  %out.idx = add nuw nsw i64 %t.T, %t2
  %out.ptr = getelementptr inbounds double, ptr %out, i64 %out.idx
  store double %acc.next, ptr %out.ptr, align 8
  %t2.next = add nuw nsw i64 %t2, 1
  %t2.cmp = icmp eq i64 %t2.next, %t.lim
  br i1 %t2.cmp, label %loop.t.latch, label %loop.t2

loop.t.latch:
  %t.next = add nuw nsw i64 %t, 1
  %t.cmp = icmp eq i64 %t.next, 4
  br i1 %t.cmp, label %exit, label %loop.t

exit:
  ret void
}

; 4. Split-mode matmul where iteration o == 0 conditionally skips loading inp:
;    BT=3, OC=4, C=2 -> inp omits o (48 bytes, not 192), weight omits bt (64 bytes, not 192).
define void @skip_iter0(ptr noalias %out, ptr noalias %inp, ptr noalias %weight) {
entry:
  br label %loop.bt

loop.bt:
  %bt = phi i64 [ 0, %entry ], [ %bt.next, %loop.bt.latch ]
  %bt.c = mul nuw nsw i64 %bt, 2
  %bt.oc = mul nuw nsw i64 %bt, 4
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %loop.bt ], [ %o.next, %loop.o.latch ]
  %o.c = mul nuw nsw i64 %o, 2
  %skip = icmp eq i64 %o, 0
  br i1 %skip, label %loop.o.skip, label %loop.i

loop.o.skip:
  %out.skip.idx = add nuw nsw i64 %bt.oc, %o
  %out.skip.ptr = getelementptr inbounds double, ptr %out, i64 %out.skip.idx
  store double 0.0, ptr %out.skip.ptr, align 8
  br label %loop.o.latch

loop.i:
  %i = phi i64 [ 0, %loop.o ], [ %i.next, %loop.i ]
  %acc = phi double [ 0.0, %loop.o ], [ %acc.next, %loop.i ]
  %inp.idx = add nuw nsw i64 %bt.c, %i
  %inp.ptr = getelementptr inbounds double, ptr %inp, i64 %inp.idx
  %inp.val = load double, ptr %inp.ptr, align 8
  %w.idx = add nuw nsw i64 %o.c, %i
  %w.ptr = getelementptr inbounds double, ptr %weight, i64 %w.idx
  %w.val = load double, ptr %w.ptr, align 8
  %prod = fmul double %inp.val, %w.val
  %acc.next = fadd double %acc, %prod
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 2
  br i1 %i.cmp, label %loop.o.store, label %loop.i

loop.o.store:
  %out.idx = add nuw nsw i64 %bt.oc, %o
  %out.ptr = getelementptr inbounds double, ptr %out, i64 %out.idx
  store double %acc.next, ptr %out.ptr, align 8
  br label %loop.o.latch

loop.o.latch:
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 4
  br i1 %o.cmp, label %loop.bt.latch, label %loop.o

loop.bt.latch:
  %bt.next = add nuw nsw i64 %bt, 1
  %bt.cmp = icmp eq i64 %bt.next, 3
  br i1 %bt.cmp, label %exit, label %loop.bt

exit:
  ret void
}

; 5. Negative soundness test in split mode (cross-iteration memory mutation):
;    A[i] address is invariant in o, but A[o & 1] is mutated in loop.o -> MUST NOT omit o.
;    Cache must stay full 4*3*8 = 96 bytes (not 24).
define void @cross_iter_alias_split(ptr noalias %out, ptr noalias %A) {
entry:
  br label %loop.o

loop.o:
  %o = phi i64 [ 0, %entry ], [ %o.next, %loop.o.latch ]
  %acc.o = phi double [ 0.0, %entry ], [ %acc.next, %loop.o.latch ]
  br label %loop.i

loop.i:
  %i = phi i64 [ 0, %loop.o ], [ %i.next, %loop.i ]
  %acc = phi double [ %acc.o, %loop.o ], [ %acc.next, %loop.i ]
  %a.ptr = getelementptr inbounds double, ptr %A, i64 %i
  %v = load double, ptr %a.ptr, align 8
  %sq = fmul double %v, %v
  %acc.next = fadd double %acc, %sq
  %i.next = add nuw nsw i64 %i, 1
  %i.cmp = icmp eq i64 %i.next, 3
  br i1 %i.cmp, label %loop.o.latch, label %loop.i

loop.o.latch:
  %mod = and i64 %o, 1
  %am.ptr = getelementptr inbounds double, ptr %A, i64 %mod
  %old = load double, ptr %am.ptr, align 8
  %newv = fadd double %old, 5.000000e-01
  store double %newv, ptr %am.ptr, align 8
  %o.next = add nuw nsw i64 %o, 1
  %o.cmp = icmp eq i64 %o.next, 4
  br i1 %o.cmp, label %exit, label %loop.o

exit:
  store double %acc.next, ptr %out, align 8
  ret void
}

define i32 @test_matmul() {
entry:
  %out = alloca [15 x double], align 16
  %dout = alloca [15 x double], align 16
  %inp = alloca [12 x double], align 16
  %dinp = alloca [12 x double], align 16
  %w = alloca [20 x double], align 16
  %dw = alloca [20 x double], align 16
  %inp.orig = alloca [12 x double], align 16
  %w.orig = alloca [20 x double], align 16
  br label %init.inp

init.inp:
  %i0 = phi i64 [ 0, %entry ], [ %i0.next, %init.inp ]
  %i0.d = sitofp i64 %i0 to double
  %v0 = fadd double %i0.d, 1.0
  %p.inp = getelementptr inbounds double, ptr %inp, i64 %i0
  store double %v0, ptr %p.inp, align 8
  %p.inp.o = getelementptr inbounds double, ptr %inp.orig, i64 %i0
  store double %v0, ptr %p.inp.o, align 8
  %p.dinp = getelementptr inbounds double, ptr %dinp, i64 %i0
  store double 0.0, ptr %p.dinp, align 8
  %i0.next = add nuw nsw i64 %i0, 1
  %c0 = icmp eq i64 %i0.next, 12
  br i1 %c0, label %init.w, label %init.inp

init.w:
  %i1 = phi i64 [ 0, %init.inp ], [ %i1.next, %init.w ]
  %i1.d = sitofp i64 %i1 to double
  %v1 = fmul double %i1.d, 2.500000e-01
  %v1b = fadd double %v1, 5.000000e-01
  %p.w = getelementptr inbounds double, ptr %w, i64 %i1
  store double %v1b, ptr %p.w, align 8
  %p.w.o = getelementptr inbounds double, ptr %w.orig, i64 %i1
  store double %v1b, ptr %p.w.o, align 8
  %p.dw = getelementptr inbounds double, ptr %dw, i64 %i1
  store double 0.0, ptr %p.dw, align 8
  %i1.next = add nuw nsw i64 %i1, 1
  %c1 = icmp eq i64 %i1.next, 20
  br i1 %c1, label %init.out, label %init.w

init.out:
  %i2 = phi i64 [ 0, %init.w ], [ %i2.next, %init.out ]
  %i2.d = sitofp i64 %i2 to double
  %v2 = fadd double %i2.d, 1.0
  %p.out = getelementptr inbounds double, ptr %out, i64 %i2
  store double 0.0, ptr %p.out, align 8
  %p.dout = getelementptr inbounds double, ptr %dout, i64 %i2
  store double %v2, ptr %p.dout, align 8
  %i2.next = add nuw nsw i64 %i2, 1
  %c2 = icmp eq i64 %i2.next, 15
  br i1 %c2, label %run.split, label %init.out

run.split:
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @matmul_split, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %inp, ptr %dinp, metadata !"enzyme_dup", ptr %w, ptr %dw)
  br label %clobber.inp

clobber.inp:
  %ci = phi i64 [ 0, %run.split ], [ %ci.next, %clobber.inp ]
  %pci = getelementptr inbounds double, ptr %inp, i64 %ci
  store double -9.990000e+02, ptr %pci, align 8
  %ci.next = add nuw nsw i64 %ci, 1
  %cc = icmp eq i64 %ci.next, 12
  br i1 %cc, label %clobber.w, label %clobber.inp

clobber.w:
  %cw = phi i64 [ 0, %clobber.inp ], [ %cw.next, %clobber.w ]
  %pcw = getelementptr inbounds double, ptr %w, i64 %cw
  store double -9.990000e+02, ptr %pcw, align 8
  %cw.next = add nuw nsw i64 %cw, 1
  %ccw = icmp eq i64 %cw.next, 20
  br i1 %ccw, label %do.rev, label %clobber.w

do.rev:
  call void (ptr, ...) @__enzyme_reverse(ptr @matmul_split, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %inp, ptr %dinp, metadata !"enzyme_dup", ptr %w, ptr %dw, ptr %tape)
  br label %chk.dinp.bt

chk.dinp.bt:
  %bt = phi i64 [ 0, %do.rev ], [ %bt.n, %chk.dinp.bt.l ]
  br label %chk.dinp.i

chk.dinp.i:
  %ii = phi i64 [ 0, %chk.dinp.bt ], [ %ii.n, %chk.dinp.i.ok ]
  br label %chk.dinp.o

chk.dinp.o:
  %oo = phi i64 [ 0, %chk.dinp.i ], [ %oo.n, %chk.dinp.o ]
  %exp = phi double [ 0.0, %chk.dinp.i ], [ %exp.n, %chk.dinp.o ]
  %bt5 = mul nuw nsw i64 %bt, 5
  %do.idx = add nuw nsw i64 %bt5, %oo
  %do.d = sitofp i64 %do.idx to double
  %do.v = fadd double %do.d, 1.0
  %oo4 = mul nuw nsw i64 %oo, 4
  %wo.idx = add nuw nsw i64 %oo4, %ii
  %wo.p = getelementptr inbounds double, ptr %w.orig, i64 %wo.idx
  %wo.v = load double, ptr %wo.p, align 8
  %term = fmul double %do.v, %wo.v
  %exp.n = fadd double %exp, %term
  %oo.n = add nuw nsw i64 %oo, 1
  %oo.c = icmp eq i64 %oo.n, 5
  br i1 %oo.c, label %chk.dinp.i.l, label %chk.dinp.o

chk.dinp.i.l:
  %bt4 = mul nuw nsw i64 %bt, 4
  %di.idx = add nuw nsw i64 %bt4, %ii
  %di.p = getelementptr inbounds double, ptr %dinp, i64 %di.idx
  %di.v = load double, ptr %di.p, align 8
  %diff = fsub double %di.v, %exp.n
  %adiff = call double @llvm.fabs.f64(double %diff)
  %bad = fcmp ogt double %adiff, 1.000000e-09
  br i1 %bad, label %fail1, label %chk.dinp.i.ok

chk.dinp.i.ok:
  %ii.n = add nuw nsw i64 %ii, 1
  %ii.c = icmp eq i64 %ii.n, 4
  br i1 %ii.c, label %chk.dinp.bt.l, label %chk.dinp.i

chk.dinp.bt.l:
  %bt.n = add nuw nsw i64 %bt, 1
  %bt.c = icmp eq i64 %bt.n, 3
  br i1 %bt.c, label %chk.dw.o, label %chk.dinp.bt

chk.dw.o:
  %wo = phi i64 [ 0, %chk.dinp.bt.l ], [ %wo.n, %chk.dw.o.l ]
  br label %chk.dw.i

chk.dw.i:
  %wi = phi i64 [ 0, %chk.dw.o ], [ %wi.n, %chk.dw.i.ok ]
  br label %chk.dw.bt

chk.dw.bt:
  %wbt = phi i64 [ 0, %chk.dw.i ], [ %wbt.n, %chk.dw.bt ]
  %wexp = phi double [ 0.0, %chk.dw.i ], [ %wexp.n, %chk.dw.bt ]
  %wbt5 = mul nuw nsw i64 %wbt, 5
  %wdo.idx = add nuw nsw i64 %wbt5, %wo
  %wdo.d = sitofp i64 %wdo.idx to double
  %wdo.v = fadd double %wdo.d, 1.0
  %wbt4 = mul nuw nsw i64 %wbt, 4
  %io.idx = add nuw nsw i64 %wbt4, %wi
  %io.p = getelementptr inbounds double, ptr %inp.orig, i64 %io.idx
  %io.v = load double, ptr %io.p, align 8
  %wterm = fmul double %wdo.v, %io.v
  %wexp.n = fadd double %wexp, %wterm
  %wbt.n = add nuw nsw i64 %wbt, 1
  %wbt.c = icmp eq i64 %wbt.n, 3
  br i1 %wbt.c, label %chk.dw.i.l, label %chk.dw.bt

chk.dw.i.l:
  %wo4 = mul nuw nsw i64 %wo, 4
  %dw.idx = add nuw nsw i64 %wo4, %wi
  %dw.p = getelementptr inbounds double, ptr %dw, i64 %dw.idx
  %dw.v = load double, ptr %dw.p, align 8
  %wdiff = fsub double %dw.v, %wexp.n
  %awdiff = call double @llvm.fabs.f64(double %wdiff)
  %wbad = fcmp ogt double %awdiff, 1.000000e-09
  br i1 %wbad, label %fail2, label %chk.dw.i.ok

chk.dw.i.ok:
  %wi.n = add nuw nsw i64 %wi, 1
  %wi.c = icmp eq i64 %wi.n, 4
  br i1 %wi.c, label %chk.dw.o.l, label %chk.dw.i

chk.dw.o.l:
  %wo.n = add nuw nsw i64 %wo, 1
  %wo.c = icmp eq i64 %wo.n, 5
  br i1 %wo.c, label %test.fwdsplit, label %chk.dw.o

test.fwdsplit:
  %fwd.dout = alloca [15 x double], align 16
  %fwd.dinp = alloca [12 x double], align 16
  %fwd.dw = alloca [20 x double], align 16
  br label %init.fwd.inp

init.fwd.inp:
  %fi0 = phi i64 [ 0, %test.fwdsplit ], [ %fi0.n, %init.fwd.inp ]
  %fp.io = getelementptr inbounds double, ptr %inp.orig, i64 %fi0
  %fv0 = load double, ptr %fp.io, align 8
  %fp.i = getelementptr inbounds double, ptr %inp, i64 %fi0
  store double %fv0, ptr %fp.i, align 8
  %fp.di = getelementptr inbounds double, ptr %fwd.dinp, i64 %fi0
  store double 1.0, ptr %fp.di, align 8
  %fi0.n = add nuw nsw i64 %fi0, 1
  %fc0 = icmp eq i64 %fi0.n, 12
  br i1 %fc0, label %init.fwd.w, label %init.fwd.inp

init.fwd.w:
  %fi1 = phi i64 [ 0, %init.fwd.inp ], [ %fi1.n, %init.fwd.w ]
  %fp.wo = getelementptr inbounds double, ptr %w.orig, i64 %fi1
  %fv1 = load double, ptr %fp.wo, align 8
  %fp.w = getelementptr inbounds double, ptr %w, i64 %fi1
  store double %fv1, ptr %fp.w, align 8
  %fp.dw = getelementptr inbounds double, ptr %fwd.dw, i64 %fi1
  store double 0.0, ptr %fp.dw, align 8
  %fi1.n = add nuw nsw i64 %fi1, 1
  %fc1 = icmp eq i64 %fi1.n, 20
  br i1 %fc1, label %run.fwdsplit, label %init.fwd.w

run.fwdsplit:
  %tape2 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @matmul_split, metadata !"enzyme_dup", ptr %out, ptr %fwd.dout, metadata !"enzyme_dup", ptr %inp, ptr %fwd.dinp, metadata !"enzyme_dup", ptr %w, ptr %fwd.dw)
  br label %clobber.fwd

clobber.fwd:
  %cf = phi i64 [ 0, %run.fwdsplit ], [ %cf.n, %clobber.fwd ]
  %pcf = getelementptr inbounds double, ptr %w, i64 %cf
  store double -7.770000e+02, ptr %pcf, align 8
  %cf.n = add nuw nsw i64 %cf, 1
  %cfc = icmp eq i64 %cf.n, 20
  br i1 %cfc, label %do.fwdsplit, label %clobber.fwd

do.fwdsplit:
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @matmul_split, metadata !"enzyme_nofree", metadata !"enzyme_dup", ptr %out, ptr %fwd.dout, metadata !"enzyme_dup", ptr %inp, ptr %fwd.dinp, metadata !"enzyme_dup", ptr %w, ptr %fwd.dw, ptr %tape2)
  br label %chk.fwd

chk.fwd:
  %fi = phi i64 [ 0, %do.fwdsplit ], [ %fi.n, %chk.fwd ]
  %fexp = phi double [ 0.0, %do.fwdsplit ], [ %fexp.n, %chk.fwd ]
  %fwp = getelementptr inbounds double, ptr %w.orig, i64 %fi
  %fwv = load double, ptr %fwp, align 8
  %fexp.n = fadd double %fexp, %fwv
  %fi.n = add nuw nsw i64 %fi, 1
  %fc2 = icmp eq i64 %fi.n, 4
  br i1 %fc2, label %chk.fwd.done, label %chk.fwd

chk.fwd.done:
  %fgot = load double, ptr %fwd.dout, align 8
  %fdiff = fsub double %fgot, %fexp.n
  %fadiff = call double @llvm.fabs.f64(double %fdiff)
  %fbad = fcmp ogt double %fadiff, 1.000000e-09
  br i1 %fbad, label %fail3, label %ok

fail1:
  ret i32 1

fail2:
  ret i32 2

fail3:
  ret i32 3

ok:
  ret i32 0
}

define i32 @test_matmul_4d() {
entry:
  %out = alloca [12 x double], align 16
  %dout = alloca [12 x double], align 16
  %inp = alloca [16 x double], align 16
  %dinp = alloca [16 x double], align 16
  %w = alloca [12 x double], align 16
  %dw = alloca [12 x double], align 16
  %inp.orig = alloca [16 x double], align 16
  %w.orig = alloca [12 x double], align 16
  br label %init.inp

init.inp:
  %i0 = phi i64 [ 0, %entry ], [ %i0.n, %init.inp ]
  %i0.d = sitofp i64 %i0 to double
  %v0 = fadd double %i0.d, 1.0
  %pi = getelementptr inbounds double, ptr %inp, i64 %i0
  store double %v0, ptr %pi, align 8
  %pio = getelementptr inbounds double, ptr %inp.orig, i64 %i0
  store double %v0, ptr %pio, align 8
  %pdi = getelementptr inbounds double, ptr %dinp, i64 %i0
  store double 0.0, ptr %pdi, align 8
  %i0.n = add nuw nsw i64 %i0, 1
  %c0 = icmp eq i64 %i0.n, 16
  br i1 %c0, label %init.w, label %init.inp

init.w:
  %i1 = phi i64 [ 0, %init.inp ], [ %i1.n, %init.w ]
  %i1.d = sitofp i64 %i1 to double
  %v1 = fmul double %i1.d, 5.000000e-01
  %v1b = fadd double %v1, 1.0
  %pw = getelementptr inbounds double, ptr %w, i64 %i1
  store double %v1b, ptr %pw, align 8
  %pwo = getelementptr inbounds double, ptr %w.orig, i64 %i1
  store double %v1b, ptr %pwo, align 8
  %pdw = getelementptr inbounds double, ptr %dw, i64 %i1
  store double 0.0, ptr %pdw, align 8
  %po = getelementptr inbounds double, ptr %out, i64 %i1
  store double 0.0, ptr %po, align 8
  %pdo = getelementptr inbounds double, ptr %dout, i64 %i1
  store double 1.0, ptr %pdo, align 8
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp eq i64 %i1.n, 12
  br i1 %c1, label %run, label %init.w

run:
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @matmul_4d_split, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %inp, ptr %dinp, metadata !"enzyme_dup", ptr %w, ptr %dw)
  br label %clobber

clobber:
  %cl = phi i64 [ 0, %run ], [ %cl.n, %clobber.next ]
  %pci = getelementptr inbounds double, ptr %inp, i64 %cl
  store double -8.880000e+02, ptr %pci, align 8
  %cl.inw = icmp ult i64 %cl, 12
  br i1 %cl.inw, label %clobber.w, label %clobber.next

clobber.w:
  %pcw = getelementptr inbounds double, ptr %w, i64 %cl
  store double -8.880000e+02, ptr %pcw, align 8
  br label %clobber.next

clobber.next:
  %cl.n = add nuw nsw i64 %cl, 1
  %clc = icmp eq i64 %cl.n, 16
  br i1 %clc, label %do.rev, label %clobber

do.rev:
  call void (ptr, ...) @__enzyme_reverse(ptr @matmul_4d_split, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %inp, ptr %dinp, metadata !"enzyme_dup", ptr %w, ptr %dw, ptr %tape)
  ; With dout == 1 everywhere: dinp[bt, i] = sum_{o=0..2} w[o, i]
  ;                            dw[o, i]    = sum_{bt=0..3} inp[bt, i]
  br label %chk.di

chk.di:
  %bt = phi i64 [ 0, %do.rev ], [ %bt.n, %chk.di.bt.l ]
  br label %chk.di.i

chk.di.i:
  %ii = phi i64 [ 0, %chk.di ], [ %ii.n, %chk.di.ok ]
  %p0 = getelementptr inbounds double, ptr %w.orig, i64 %ii
  %w0 = load double, ptr %p0, align 8
  %i4 = add nuw nsw i64 %ii, 4
  %p1 = getelementptr inbounds double, ptr %w.orig, i64 %i4
  %w1 = load double, ptr %p1, align 8
  %i8 = add nuw nsw i64 %ii, 8
  %p2 = getelementptr inbounds double, ptr %w.orig, i64 %i8
  %w2 = load double, ptr %p2, align 8
  %s01 = fadd double %w0, %w1
  %sexp = fadd double %s01, %w2
  %bt4 = mul nuw nsw i64 %bt, 4
  %didx = add nuw nsw i64 %bt4, %ii
  %dp = getelementptr inbounds double, ptr %dinp, i64 %didx
  %dv = load double, ptr %dp, align 8
  %df = fsub double %dv, %sexp
  %adf = call double @llvm.fabs.f64(double %df)
  %bad = fcmp ogt double %adf, 1.000000e-09
  br i1 %bad, label %fail, label %chk.di.ok

chk.di.ok:
  %ii.n = add nuw nsw i64 %ii, 1
  %ic = icmp eq i64 %ii.n, 4
  br i1 %ic, label %chk.di.bt.l, label %chk.di.i

chk.di.bt.l:
  %bt.n = add nuw nsw i64 %bt, 1
  %bc = icmp eq i64 %bt.n, 4
  br i1 %bc, label %chk.dw, label %chk.di

chk.dw:
  %wo = phi i64 [ 0, %chk.di.bt.l ], [ %wo.n, %chk.dw.o.l ]
  br label %chk.dw.i

chk.dw.i:
  %wi = phi i64 [ 0, %chk.dw ], [ %wi.n, %chk.dw.ok ]
  %q0 = getelementptr inbounds double, ptr %inp.orig, i64 %wi
  %v0r = load double, ptr %q0, align 8
  %wi4 = add nuw nsw i64 %wi, 4
  %q1 = getelementptr inbounds double, ptr %inp.orig, i64 %wi4
  %v1r = load double, ptr %q1, align 8
  %wi8 = add nuw nsw i64 %wi, 8
  %q2 = getelementptr inbounds double, ptr %inp.orig, i64 %wi8
  %v2r = load double, ptr %q2, align 8
  %wi12 = add nuw nsw i64 %wi, 12
  %q3 = getelementptr inbounds double, ptr %inp.orig, i64 %wi12
  %v3r = load double, ptr %q3, align 8
  %t01 = fadd double %v0r, %v1r
  %t23 = fadd double %v2r, %v3r
  %texp = fadd double %t01, %t23
  %wo4 = mul nuw nsw i64 %wo, 4
  %widx = add nuw nsw i64 %wo4, %wi
  %wp = getelementptr inbounds double, ptr %dw, i64 %widx
  %wv = load double, ptr %wp, align 8
  %wdf = fsub double %wv, %texp
  %awdf = call double @llvm.fabs.f64(double %wdf)
  %wbad = fcmp ogt double %awdf, 1.000000e-09
  br i1 %wbad, label %fail, label %chk.dw.ok

chk.dw.ok:
  %wi.n = add nuw nsw i64 %wi, 1
  %wic = icmp eq i64 %wi.n, 4
  br i1 %wic, label %chk.dw.o.l, label %chk.dw.i

chk.dw.o.l:
  %wo.n = add nuw nsw i64 %wo, 1
  %woc = icmp eq i64 %wo.n, 3
  br i1 %woc, label %ok, label %chk.dw

fail:
  ret i32 10

ok:
  ret i32 0
}

define i32 @test_triangular_attn() {
entry:
  %out = alloca [16 x double], align 16
  %dout = alloca [16 x double], align 16
  %q = alloca [12 x double], align 16
  %dq = alloca [12 x double], align 16
  %k = alloca [12 x double], align 16
  %dk = alloca [12 x double], align 16
  %q.orig = alloca [12 x double], align 16
  %k.orig = alloca [12 x double], align 16
  br label %init.qk

init.qk:
  %i0 = phi i64 [ 0, %entry ], [ %i0.n, %init.qk ]
  %i0.d = sitofp i64 %i0 to double
  %qv = fadd double %i0.d, 1.0
  %kv0 = fmul double %i0.d, 5.000000e-01
  %kv = fadd double %kv0, 1.0
  %pq = getelementptr inbounds double, ptr %q, i64 %i0
  store double %qv, ptr %pq, align 8
  %pqo = getelementptr inbounds double, ptr %q.orig, i64 %i0
  store double %qv, ptr %pqo, align 8
  %pdq = getelementptr inbounds double, ptr %dq, i64 %i0
  store double 0.0, ptr %pdq, align 8
  %pk = getelementptr inbounds double, ptr %k, i64 %i0
  store double %kv, ptr %pk, align 8
  %pko = getelementptr inbounds double, ptr %k.orig, i64 %i0
  store double %kv, ptr %pko, align 8
  %pdk = getelementptr inbounds double, ptr %dk, i64 %i0
  store double 0.0, ptr %pdk, align 8
  %i0.n = add nuw nsw i64 %i0, 1
  %c0 = icmp eq i64 %i0.n, 12
  br i1 %c0, label %init.out, label %init.qk

init.out:
  %i1 = phi i64 [ 0, %init.qk ], [ %i1.n, %init.out ]
  %po = getelementptr inbounds double, ptr %out, i64 %i1
  store double 0.0, ptr %po, align 8
  %pdo = getelementptr inbounds double, ptr %dout, i64 %i1
  store double 1.0, ptr %pdo, align 8
  %i1.n = add nuw nsw i64 %i1, 1
  %c1 = icmp eq i64 %i1.n, 16
  br i1 %c1, label %run, label %init.out

run:
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @triangular_attn_split, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %k, ptr %dk)
  br label %clobber

clobber:
  %cl = phi i64 [ 0, %run ], [ %cl.n, %clobber ]
  %pcq = getelementptr inbounds double, ptr %q, i64 %cl
  store double -5.550000e+02, ptr %pcq, align 8
  %pck = getelementptr inbounds double, ptr %k, i64 %cl
  store double -5.550000e+02, ptr %pck, align 8
  %cl.n = add nuw nsw i64 %cl, 1
  %clc = icmp eq i64 %cl.n, 12
  br i1 %clc, label %do.rev, label %clobber

do.rev:
  call void (ptr, ...) @__enzyme_reverse(ptr @triangular_attn_split, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %k, ptr %dk, ptr %tape)
  br label %chk.t

chk.t:
  %t = phi i64 [ 0, %do.rev ], [ %t.n, %chk.t.l ]
  %tlim = add nuw nsw i64 %t, 1
  br label %chk.h

chk.h:
  %h = phi i64 [ 0, %chk.t ], [ %h.n, %chk.h.ok ]
  br label %chk.t2

chk.t2:
  %t2 = phi i64 [ 0, %chk.h ], [ %t2.n, %chk.t2 ]
  %dq.exp = phi double [ 0.0, %chk.h ], [ %dq.exp.n, %chk.t2 ]
  %t2.3 = mul nuw nsw i64 %t2, 3
  %ko.idx = add nuw nsw i64 %t2.3, %h
  %ko.p = getelementptr inbounds double, ptr %k.orig, i64 %ko.idx
  %ko.v = load double, ptr %ko.p, align 8
  %dq.exp.n = fadd double %dq.exp, %ko.v
  %t2.n = add nuw nsw i64 %t2, 1
  %t2.c = icmp eq i64 %t2.n, %tlim
  br i1 %t2.c, label %chk.dq, label %chk.t2

chk.dq:
  %t3 = mul nuw nsw i64 %t, 3
  %dq.idx = add nuw nsw i64 %t3, %h
  %dq.p = getelementptr inbounds double, ptr %dq, i64 %dq.idx
  %dq.v = load double, ptr %dq.p, align 8
  %dq.d = fsub double %dq.v, %dq.exp.n
  %dq.ad = call double @llvm.fabs.f64(double %dq.d)
  %dq.bad = fcmp ogt double %dq.ad, 1.000000e-09
  br i1 %dq.bad, label %fail, label %chk.h.ok

chk.h.ok:
  %h.n = add nuw nsw i64 %h, 1
  %h.c = icmp eq i64 %h.n, 3
  br i1 %h.c, label %chk.t.l, label %chk.h

chk.t.l:
  %t.n = add nuw nsw i64 %t, 1
  %t.c = icmp eq i64 %t.n, 4
  br i1 %t.c, label %chk.dk.t2, label %chk.t

chk.dk.t2:
  %kt2 = phi i64 [ 0, %chk.t.l ], [ %kt2.n, %chk.dk.t2.l ]
  br label %chk.dk.h

chk.dk.h:
  %kh = phi i64 [ 0, %chk.dk.t2 ], [ %kh.n, %chk.dk.h.ok ]
  br label %chk.dk.t

chk.dk.t:
  %kt = phi i64 [ %kt2, %chk.dk.h ], [ %kt.n, %chk.dk.t ]
  %dk.exp = phi double [ 0.0, %chk.dk.h ], [ %dk.exp.n, %chk.dk.t ]
  %kt3 = mul nuw nsw i64 %kt, 3
  %qo.idx = add nuw nsw i64 %kt3, %kh
  %qo.p = getelementptr inbounds double, ptr %q.orig, i64 %qo.idx
  %qo.v = load double, ptr %qo.p, align 8
  %dk.exp.n = fadd double %dk.exp, %qo.v
  %kt.n = add nuw nsw i64 %kt, 1
  %kt.c = icmp eq i64 %kt.n, 4
  br i1 %kt.c, label %chk.dk, label %chk.dk.t

chk.dk:
  %kt2.3 = mul nuw nsw i64 %kt2, 3
  %dk.idx = add nuw nsw i64 %kt2.3, %kh
  %dk.p = getelementptr inbounds double, ptr %dk, i64 %dk.idx
  %dk.v = load double, ptr %dk.p, align 8
  %dk.d = fsub double %dk.v, %dk.exp.n
  %dk.ad = call double @llvm.fabs.f64(double %dk.d)
  %dk.bad = fcmp ogt double %dk.ad, 1.000000e-09
  br i1 %dk.bad, label %fail, label %chk.dk.h.ok

chk.dk.h.ok:
  %kh.n = add nuw nsw i64 %kh, 1
  %kh.c = icmp eq i64 %kh.n, 3
  br i1 %kh.c, label %chk.dk.t2.l, label %chk.dk.h

chk.dk.t2.l:
  %kt2.n = add nuw nsw i64 %kt2, 1
  %kt2.c = icmp eq i64 %kt2.n, 4
  br i1 %kt2.c, label %ok, label %chk.dk.t2

fail:
  ret i32 4

ok:
  ret i32 0
}

define i32 @test_skip_and_alias() {
entry:
  %out = alloca [12 x double], align 16
  %dout = alloca [12 x double], align 16
  %inp = alloca [6 x double], align 16
  %dinp = alloca [6 x double], align 16
  %w = alloca [8 x double], align 16
  %dw = alloca [8 x double], align 16
  br label %init

init:
  %i = phi i64 [ 0, %entry ], [ %i.n, %init ]
  %po = getelementptr inbounds double, ptr %out, i64 %i
  store double 0.0, ptr %po, align 8
  %pdo = getelementptr inbounds double, ptr %dout, i64 %i
  store double 1.0, ptr %pdo, align 8
  %i.n = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.n, 12
  br i1 %c, label %init.iw, label %init

init.iw:
  %j = phi i64 [ 0, %init ], [ %j.n, %init.iw.l ]
  %jd = sitofp i64 %j to double
  %jv = fadd double %jd, 1.0
  %pw = getelementptr inbounds double, ptr %w, i64 %j
  store double %jv, ptr %pw, align 8
  %pdw = getelementptr inbounds double, ptr %dw, i64 %j
  store double 0.0, ptr %pdw, align 8
  %in6 = icmp ult i64 %j, 6
  br i1 %in6, label %set.inp, label %init.iw.l

set.inp:
  %pi = getelementptr inbounds double, ptr %inp, i64 %j
  store double %jv, ptr %pi, align 8
  %pdi = getelementptr inbounds double, ptr %dinp, i64 %j
  store double 0.0, ptr %pdi, align 8
  br label %init.iw.l

init.iw.l:
  %j.n = add nuw nsw i64 %j, 1
  %c2 = icmp eq i64 %j.n, 8
  br i1 %c2, label %run.skip, label %init.iw

run.skip:
  %stape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @skip_iter0, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %inp, ptr %dinp, metadata !"enzyme_dup", ptr %w, ptr %dw)
  br label %clobber.s

clobber.s:
  %cs = phi i64 [ 0, %run.skip ], [ %cs.n, %clobber.s ]
  %pcs = getelementptr inbounds double, ptr %inp, i64 %cs
  store double -1.230000e+02, ptr %pcs, align 8
  %cs.n = add nuw nsw i64 %cs, 1
  %csc = icmp eq i64 %cs.n, 6
  br i1 %csc, label %rev.skip, label %clobber.s

rev.skip:
  call void (ptr, ...) @__enzyme_reverse(ptr @skip_iter0, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %inp, ptr %dinp, metadata !"enzyme_dup", ptr %w, ptr %dw, ptr %stape)
  ; dw[2] (o=1, i=0) = inp[0]+inp[2]+inp[4] = 1+3+5 = 9.0
  %dw2.p = getelementptr inbounds double, ptr %dw, i64 2
  %dw2 = load double, ptr %dw2.p, align 8
  %d2 = fsub double %dw2, 9.0
  %ad2 = call double @llvm.fabs.f64(double %d2)
  %b2 = fcmp ogt double %ad2, 1.000000e-09
  br i1 %b2, label %fail, label %run.alias

run.alias:
  %aout = alloca double, align 8
  %adout = alloca double, align 8
  %A = alloca [3 x double], align 16
  %dA = alloca [3 x double], align 16
  store double 0.0, ptr %aout, align 8
  store double 1.0, ptr %adout, align 8
  %a0 = getelementptr inbounds double, ptr %A, i64 0
  %a1 = getelementptr inbounds double, ptr %A, i64 1
  %a2 = getelementptr inbounds double, ptr %A, i64 2
  store double 1.0, ptr %a0, align 8
  store double 2.0, ptr %a1, align 8
  store double 3.0, ptr %a2, align 8
  %da0 = getelementptr inbounds double, ptr %dA, i64 0
  %da1 = getelementptr inbounds double, ptr %dA, i64 1
  %da2 = getelementptr inbounds double, ptr %dA, i64 2
  store double 0.0, ptr %da0, align 8
  store double 0.0, ptr %da1, align 8
  store double 0.0, ptr %da2, align 8
  %atape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @cross_iter_alias_split, metadata !"enzyme_dup", ptr %aout, ptr %adout, metadata !"enzyme_dup", ptr %A, ptr %dA)
  call void (ptr, ...) @__enzyme_reverse(ptr @cross_iter_alias_split, metadata !"enzyme_dup", ptr %aout, ptr %adout, metadata !"enzyme_dup", ptr %A, ptr %dA, ptr %atape)
  ; A[0] values across o=0..3: 1.0, 1.5, 1.5, 2.0 -> d/dA[0] = 2*(1.0+1.5+1.5+2.0) = 12.0
  %got.da0 = load double, ptr %da0, align 8
  %ad0 = fsub double %got.da0, 1.200000e+01
  %aad0 = call double @llvm.fabs.f64(double %ad0)
  %ba0 = fcmp ogt double %aad0, 1.000000e-09
  br i1 %ba0, label %fail, label %ok

fail:
  ret i32 5

ok:
  ret i32 0
}

define i32 @main() {
entry:
  %r1 = call i32 @test_matmul()
  %c1 = icmp ne i32 %r1, 0
  br i1 %c1, label %bad1, label %t2

bad1:
  ret i32 %r1

t2:
  %r2 = call i32 @test_matmul_4d()
  %c2 = icmp ne i32 %r2, 0
  br i1 %c2, label %bad2, label %t3

bad2:
  ret i32 %r2

t3:
  %r3 = call i32 @test_triangular_attn()
  %c3 = icmp ne i32 %r3, 0
  br i1 %c3, label %bad3, label %t4

bad3:
  ret i32 %r3

t4:
  %r4 = call i32 @test_skip_and_alias()
  ret i32 %r4
}

; CHECK-LABEL: define internal ptr @augmented_matmul_split(
; CHECK: @malloc(i64 16)
; CHECK: @malloc(i64 96)
; CHECK: @malloc(i64 160)
; CHECK-NOT: @malloc(i64 480)
; CHECK: ret ptr

; CHECK-LABEL: define internal void @diffematmul_split(
; CHECK-SAME: ptr %tapeArg)
; CHECK: load { ptr, ptr }, ptr %tapeArg

; CHECK-LABEL: define internal void @fwddiffematmul_split(
; CHECK-SAME: ptr %tapeArg)
; CHECK: load { ptr, ptr }, ptr %tapeArg

; CHECK-LABEL: define internal ptr @augmented_matmul_4d_split(
; CHECK: @malloc(i64 16)
; CHECK: @malloc(i64 128)
; CHECK: @malloc(i64 96)
; CHECK-NOT: @malloc(i64 384)
; CHECK: ret ptr

; CHECK-LABEL: define internal ptr @augmented_triangular_attn_split(
; CHECK: @malloc(i64 16)
; CHECK: @malloc(i64 96)
; CHECK: @malloc(i64 32)
; CHECK: @malloc(i64 %mallocsize)
; CHECK: ret ptr

; CHECK-LABEL: define internal ptr @augmented_skip_iter0(
; CHECK: @malloc(i64 16)
; CHECK: @malloc(i64 48)
; CHECK: @malloc(i64 64)
; CHECK-NOT: @malloc(i64 192)
; CHECK: ret ptr

; CHECK-LABEL: define internal ptr @augmented_cross_iter_alias_split(
; CHECK: @malloc(i64 8)
; CHECK: @malloc(i64 96)
; CHECK-NOT: @malloc(i64 24)
; CHECK: ret ptr

; DISABLED-LABEL: define internal ptr @augmented_matmul_split(
; DISABLED: @malloc(i64 480)
; DISABLED: @malloc(i64 480)

; DISABLED-LABEL: define internal ptr @augmented_matmul_4d_split(
; DISABLED: @malloc(i64 384)
; DISABLED: @malloc(i64 384)

; DISABLED-LABEL: define internal ptr @augmented_triangular_attn_split(
; DISABLED: @malloc(i64 32)
; DISABLED: @malloc(i64 32)

; DISABLED-LABEL: define internal ptr @augmented_skip_iter0(
; DISABLED: @malloc(i64 192)
; DISABLED: @malloc(i64 192)

; DISABLED-LABEL: define internal ptr @augmented_cross_iter_alias_split(
; DISABLED: @malloc(i64 96)
