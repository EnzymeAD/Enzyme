; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-global-activity=1 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; In split mode the augmented forward pass and the reverse pass must lay out
; the caches of %v and %vm the same way. The two loads read the same memory
; one outer iteration apart, so they may share a cache. Whether they do
; depends on the cache layout, and computeMinCache asks while it still decides
; what to cache. The augmented pass may reuse the trip counts %ni1 and %nj1
; at the outer preheader only once it knows that they are cached. Asking for
; the layout before that recorded that the inner loop has a cache chunk of
; its own; the caches created afterwards were flat, and the reverse pass,
; which follows the record, read the first elements of the flat cache as
; pointers.

define void @f(ptr noalias %ilo, ptr noalias %ihi, ptr noalias %jlo, ptr noalias %jhi, ptr noalias %x, ptr noalias %out) {
entry:
  %a = load i32, ptr %ilo, align 4
  %b = load i32, ptr %ihi, align 4
  %c = load i32, ptr %jlo, align 4
  %d = load i32, ptr %jhi, align 4
  %a64 = sext i32 %a to i64
  %b64 = sext i32 %b to i64
  %c64 = sext i32 %c to i64
  %d64 = sext i32 %d to i64
  %ni1 = sub nsw i64 %b64, %a64
  %ni = add nsw i64 %ni1, 1
  %nj1 = sub nsw i64 %d64, %c64
  %nj = add nsw i64 %nj1, 1
  %c1 = icmp sgt i64 %nj1, -1
  %c2 = icmp sgt i64 %ni1, -1
  %c3 = and i1 %c1, %c2
  br i1 %c3, label %outer, label %exit

outer:
  %j = phi i64 [ %c64, %entry ], [ %j.next, %latch ]
  %jc = phi i64 [ %nj, %entry ], [ %jc.next, %latch ]
  %j18 = mul nsw i64 %j, 18
  br label %inner

inner:
  %i = phi i64 [ %a64, %outer ], [ %i.next, %inner ]
  %ic = phi i64 [ %ni, %outer ], [ %ic.next, %inner ]
  %idx = add nsw i64 %j18, %i
  %p = getelementptr inbounds double, ptr %x, i64 %idx
  %v = load double, ptr %p, align 8
  %idxm = add nsw i64 %idx, -18
  %pm = getelementptr inbounds double, ptr %x, i64 %idxm
  %vm = load double, ptr %pm, align 8
  %m = fmul double %v, %vm
  %q = getelementptr inbounds double, ptr %out, i64 %idx
  store double %m, ptr %q, align 8
  %i.next = add nsw i64 %i, 1
  %ic.next = add nsw i64 %ic, -1
  %ci = icmp sgt i64 %ic, 1
  br i1 %ci, label %inner, label %latch

latch:
  %j.next = add nsw i64 %j, 1
  %jc.next = add nsw i64 %jc, -1
  %cj = icmp sgt i64 %jc, 1
  br i1 %cj, label %outer, label %exit

exit:
  ret void
}

declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @caller(ptr %ilo, ptr %ihi, ptr %jlo, ptr %jhi, ptr %x, ptr %dx, ptr %out, ptr %dout) {
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_const", ptr %ilo, metadata !"enzyme_const", ptr %ihi, metadata !"enzyme_const", ptr %jlo, metadata !"enzyme_const", ptr %jhi, ptr %x, ptr %dx, ptr %out, ptr %dout)
  call void (ptr, ...) @__enzyme_reverse(ptr @f, metadata !"enzyme_const", ptr %ilo, metadata !"enzyme_const", ptr %ihi, metadata !"enzyme_const", ptr %jlo, metadata !"enzyme_const", ptr %jhi, ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %tape)
  ret void
}

; The forward pass allocates every cache once, before the outer loop, and %v
; and %vm share one that has room for one more outer iteration ...
; CHECK: define internal ptr @augmented_f(
; CHECK: outer.preheader:
; CHECK-NEXT:   %[[nj:.+]] = add nsw i64 %nj1, 1
; CHECK-NEXT:   %[[ni:.+]] = add nsw i64 %ni1, 1
; CHECK-NEXT:   %[[n:.+]] = mul nuw nsw i64 %[[ni]], %[[nj]]
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %[[n]], 8
; CHECK-NEXT:   %idx_malloccache = {{.*}}call {{.*}}ptr @malloc(i64 %mallocsize)
; CHECK:   %[[njp:.+]] = add nuw nsw i64 %[[nj]], 1
; CHECK-NEXT:   %[[np:.+]] = mul nuw nsw i64 %[[ni]], %[[njp]]
; CHECK-NEXT:   %[[size:.+]] = mul nuw nsw i64 %[[np]], 8
; CHECK-NEXT:   %v_malloccache = {{.*}}call {{.*}}ptr @malloc(i64 %[[size]])
; CHECK: outer:
; CHECK-NOT: @malloc
; CHECK: ret ptr %tapemem

; ... and the reverse pass indexes them as flat caches too.
; CHECK: define internal void @diffef(
; CHECK-NOT: = load ptr
; CHECK: invertexit:
