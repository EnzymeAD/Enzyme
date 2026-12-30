; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=REALLOC; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=COPYOUT; fi

; Memory transfers of floating point data on allocations in a loop (see
; shadow_rev_memtransfer.ll). The shadow of such an allocation can only be
; allocated in the reverse pass if the allocation is used in its own loop
; iteration only.
;
; @realloclike is the lowering of realloc in a loop: the previous allocation is
; copied into the new one and freed in the next iteration, and the last one is
; read after the loop. @copyout copies an allocation of the loop out after the
; loop. In both, the shadow is allocated in the forward pass and cached.

; REALLOC-LABEL: define internal { double } @differealloclike(
; REALLOC: loop:
; REALLOC:   %"y'mi" = call {{.*}}ptr @malloc(i64 %bytes)
; REALLOC:   store ptr %"y'mi", ptr {{.+}}, !invariant.group
; REALLOC: invertloop:
; REALLOC:   [[DY:%.+]] = load ptr, ptr {{.+}}, !invariant.group

; COPYOUT-LABEL: define internal void @diffecopyout(
; COPYOUT: loop:
; COPYOUT:   [[SHADOW:%.+]] = tail call {{.*}}ptr @malloc(i64 8)
; COPYOUT:   store ptr [[SHADOW]], ptr {{.+}}, !invariant.group
; COPYOUT: exit:
; COPYOUT:   call void @llvm.memcpy.p0.p0.i64(ptr %out,
; COPYOUT:   getelementptr inbounds double, ptr [[SHADOW]]

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare double @__enzyme_autodiff(...)

define double @realloclike(double %inp, i64 %n) {
entry:
  %y0 = call noalias ptr @malloc(i64 8)
  store double %inp, ptr %y0, align 8
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %inext, %loop ]
  %prev = phi ptr [ %y0, %entry ], [ %y, %loop ]
  %inext = add nuw nsw i64 %i, 1
  %bytes = shl nuw nsw i64 %inext, 3
  %y = call noalias ptr @malloc(i64 %bytes)
  %oldbytes = shl nuw nsw i64 %i, 3
  call void @llvm.memcpy.p0.p0.i64(ptr "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %y, ptr %prev, i64 %oldbytes, i1 false)
  call void @free(ptr %prev)
  %lastp = getelementptr inbounds double, ptr %y, i64 %i
  %prevp = getelementptr inbounds double, ptr %lastp, i64 -1
  %old = load double, ptr %prevp, align 8
  %v = fadd double %old, %inp
  store double %v, ptr %lastp, align 8
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  %res = load double, ptr %lastp, align 8
  call void @free(ptr %y)
  ret double %res
}

define void @copyout(ptr %x, ptr %out, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %a = alloca double, align 8
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %xi, align 8
  %m = fmul double %v, %v
  store double %m, ptr %a, align 8
  %inext = add nuw i64 %i, 1
  %cmp = icmp eq i64 %inext, %n
  br i1 %cmp, label %exit, label %loop
exit:
  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %a, i64 8, i1 false)
  ret void
}

define double @drealloclike(double %x, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @realloclike, double %x, i64 %n)
  ret double %r
}

define void @dcopyout(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @copyout, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", i64 %n)
  ret void
}
