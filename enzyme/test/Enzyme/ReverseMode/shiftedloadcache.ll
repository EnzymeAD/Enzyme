; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @stencil reads q[i] and q[i-1], which the caller overwrites afterwards, so
; both loads are cached. Iteration i+1 reads as q[i-1] what iteration i read as
; q[i], and nothing in the loop writes q. One cache with a slot more than the
; loop has iterations holds both, with q[i] stored one slot further.
;
; @inplace writes q in the loop, so its loads keep a cache each.

declare void @__enzyme_autodiff(...)

define void @stencil(ptr noalias %q, ptr noalias %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %inext, %loop ]
  %p = getelementptr inbounds double, ptr %q, i64 %i
  %a = load double, ptr %p, align 8
  %im1 = add nsw i64 %i, -1
  %pm = getelementptr inbounds double, ptr %q, i64 %im1
  %b = load double, ptr %pm, align 8
  %m = fmul double %a, %b
  %po = getelementptr inbounds double, ptr %out, i64 %i
  store double %m, ptr %po, align 8
  %inext = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inext, %n
  br i1 %c, label %exit, label %loop

exit:
  ret void
}

define void @inplace(ptr noalias %q, ptr noalias %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %inext, %loop ]
  %p = getelementptr inbounds double, ptr %q, i64 %i
  %a = load double, ptr %p, align 8
  %im1 = add nsw i64 %i, -1
  %pm = getelementptr inbounds double, ptr %q, i64 %im1
  %b = load double, ptr %pm, align 8
  %m = fmul double %a, %b
  store double %m, ptr %p, align 8
  %inext = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inext, %n
  br i1 %c, label %exit, label %loop

exit:
  ret void
}

define void @caller(ptr %q, ptr %out, i64 %n) {
entry:
  call void @stencil(ptr %q, ptr %out, i64 %n)
  call void @inplace(ptr %q, ptr %out, i64 %n)
  store double 0.000000e+00, ptr %q, align 8
  ret void
}

define void @test(ptr %q, ptr %dq, ptr %out, ptr %dout, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr %q, ptr %dq, metadata !"enzyme_dup", ptr %out, ptr %dout, i64 %n)
  ret void
}

; CHECK: define internal { ptr, ptr } @augmented_inplace(
; CHECK: %a_malloccache = tail call noalias nonnull ptr @malloc(
; CHECK: %b_malloccache = tail call noalias nonnull ptr @malloc(

; CHECK: define internal { ptr, ptr } @augmented_stencil(
; CHECK:   %mallocsize = mul nuw nsw i64 %n, 8
; CHECK-NEXT:   %a_malloccache = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NOT: @malloc
; CHECK: loop:
; CHECK:   %a = load double, ptr %p
; CHECK:   %b = load double, ptr %pm
; CHECK:   [[BSLOT:%.+]] = getelementptr inbounds double, ptr %a_malloccache, i64 %iv
; CHECK-NEXT:   store double %b, ptr [[BSLOT]]
; CHECK-NEXT:   [[AIDX:%.+]] = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   [[ASLOT:%.+]] = getelementptr inbounds double, ptr %a_malloccache, i64 [[AIDX]]
; CHECK-NEXT:   store double %a, ptr [[ASLOT]]

; CHECK: define internal void @diffestencil(
; CHECK: entry:
; CHECK-NEXT:   [[TAPE:%.+]] = extractvalue { ptr, ptr } %tapeArg, {{[01]}}
; CHECK: invertentry:
; CHECK-NEXT:   tail call void @free(ptr nonnull [[TAPE]])
; CHECK-NEXT:   ret void
; CHECK: invertloop:
; CHECK:   [[BTAPE:%.+]] = extractvalue { ptr, ptr } %tapeArg, 1
; CHECK-NEXT:   [[BSLOT:%.+]] = getelementptr inbounds double, ptr [[BTAPE]], i64 %"iv'ac.0"
; CHECK-NEXT:   [[B:%.+]] = load double, ptr [[BSLOT]]
; CHECK-NEXT:   %{{.+}} = fmul fast double %{{.+}}, [[B]]
; CHECK-NEXT:   [[ATAPE:%.+]] = extractvalue { ptr, ptr } %tapeArg, 0
; CHECK-NEXT:   [[AIDX:%.+]] = add nuw nsw i64 %"iv'ac.0", 1
; CHECK-NEXT:   [[ASLOT:%.+]] = getelementptr inbounds double, ptr [[ATAPE]], i64 [[AIDX]]
; CHECK-NEXT:   [[A:%.+]] = load double, ptr [[ASLOT]]
; CHECK-NEXT:   %{{.+}} = fmul fast double %{{.+}}, [[A]]
