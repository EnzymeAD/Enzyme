; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=FLOAT; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=PTR; fi

; The derivative of a memcpy of floating point data uses the shadows only in
; the reverse pass. In @copyfloat the shadows of the local arrays %a and %b are
; therefore allocated in the reverse pass and not in the augmented forward
; pass, where they would stay zero until the reverse pass. This is the pattern
; of a Fortran array assignment to (%a) or from (%b) a local work array.
;
; In @copyptr the local array %a receives pointers through the memcpy. The
; augmented forward pass copies their shadows into the shadow of %a, so that
; shadow must be allocated there.

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @__enzyme_autodiff(...)

define void @copyfloat(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %a = call noalias ptr @malloc(i64 80)
  %b = call noalias ptr @malloc(i64 80)
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 80, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %x = load double, ptr %ap, align 8
  %sq = fmul double %x, %x
  %bp = getelementptr inbounds double, ptr %b, i64 %i
  store double %sq, ptr %bp, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 10
  br i1 %done, label %exit, label %loop

exit:
  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %b, i64 80, i1 false)
  call void @free(ptr %a)
  call void @free(ptr %b)
  ret void
}

define void @copyptr(ptr noalias nocapture readonly %pin, ptr noalias nocapture %out) noinline {
entry:
  %a = call noalias ptr @malloc(i64 80)
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %pin, i64 80, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ap = getelementptr inbounds ptr, ptr %a, i64 %i
  %p = load ptr, ptr %ap, align 8
  %x = load double, ptr %p, align 8
  %sq = fmul double %x, %x
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %sq, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 10
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  ret void
}

define void @caller(ptr %in, ptr %pin, ptr %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @copyfloat(ptr %in, ptr %out)
  call void @copyptr(ptr %pin, ptr %out)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @dcaller(ptr %in, ptr %din, ptr %pin, ptr %dpin, ptr %out, ptr %dout, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr %in, ptr %din, metadata !"enzyme_dup", ptr %pin, ptr %dpin, metadata !"enzyme_dup", ptr %out, ptr %dout, i64 %n)
  ret void
}

; FLOAT: define internal ptr @augmented_copyfloat(
; FLOAT-NEXT: entry:
; FLOAT-NEXT:   %a = call noalias ptr @malloc(i64 80)
; FLOAT-NEXT:   %b = call noalias ptr @malloc(i64 80)
; FLOAT-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 80, i1 false)
; FLOAT-NEXT:   br label %loop

; FLOAT: exit:
; FLOAT-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %b, i64 80, i1 false)
; FLOAT-NEXT:   call void @free(ptr %b)
; FLOAT-NEXT:   ret ptr %a

; FLOAT: define internal void @diffecopyfloat({{.*}}, ptr %a)
; FLOAT-NEXT: entry:
; FLOAT-NEXT:   %"a'mi" = call noalias nonnull dereferenceable(80) dereferenceable_or_null(80) ptr @malloc(i64 80)
; FLOAT-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(80) dereferenceable_or_null(80) %"a'mi", i8 0, i64 80, i1 false)
; FLOAT-NEXT:   %"b'mi" = call noalias nonnull dereferenceable(80) dereferenceable_or_null(80) ptr @malloc(i64 80)
; FLOAT-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(80) dereferenceable_or_null(80) %"b'mi", i8 0, i64 80, i1 false)
; FLOAT-NEXT:   br label %loop

; The reverse of the copy from %in into %a.
; FLOAT:   %[[ADST:.+]] = getelementptr inbounds {{.*}}, ptr %"a'mi", i64 %[[AIDX:.+]]
; FLOAT-NEXT:   %[[ADSTL:.+]] = load double, ptr %[[ADST]], align 1
; FLOAT-NEXT:   store double 0.000000e+00, ptr %[[ADST]], align 1
; FLOAT-NEXT:   %[[ASRC:.+]] = getelementptr inbounds {{.*}}, ptr %"in'", i64 %[[AIDX]]
; FLOAT-NEXT:   %[[ASRCL:.+]] = load double, ptr %[[ASRC]], align 1
; FLOAT-NEXT:   %[[ASUM:.+]] = fadd fast double %[[ASRCL]], %[[ADSTL]]
; FLOAT-NEXT:   store double %[[ASUM]], ptr %[[ASRC]], align 1

; FLOAT:   call void @free(ptr nonnull %"b'mi")
; FLOAT-NEXT:   call void @free(ptr nonnull %"a'mi")
; FLOAT-NEXT:   call void @free(ptr %a)
; FLOAT-NEXT:   ret void

; The reverse of the copy from %b into %out.
; FLOAT:   %[[BDST:.+]] = getelementptr inbounds {{.*}}, ptr %"out'", i64 %[[BIDX:.+]]
; FLOAT-NEXT:   %[[BDSTL:.+]] = load double, ptr %[[BDST]], align 1
; FLOAT-NEXT:   store double 0.000000e+00, ptr %[[BDST]], align 1
; FLOAT-NEXT:   %[[BSRC:.+]] = getelementptr inbounds {{.*}}, ptr %"b'mi", i64 %[[BIDX]]
; FLOAT-NEXT:   %[[BSRCL:.+]] = load double, ptr %[[BSRC]], align 1
; FLOAT-NEXT:   %[[BSUM:.+]] = fadd fast double %[[BSRCL]], %[[BDSTL]]
; FLOAT-NEXT:   store double %[[BSUM]], ptr %[[BSRC]], align 1

; PTR: define internal { ptr, ptr } @augmented_copyptr(
; PTR-NEXT: entry:
; PTR-NEXT:   %[[TAPE:.+]] = alloca { ptr, ptr }, align 8
; PTR-NEXT:   %"a'mi" = call noalias nonnull dereferenceable(80) dereferenceable_or_null(80) ptr @malloc(i64 80)
; PTR-NEXT:   store ptr %"a'mi", ptr %[[TAPE]], align 8
; PTR-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(80) dereferenceable_or_null(80) %"a'mi", i8 0, i64 80, i1 false)
; PTR-NEXT:   %a = call noalias nonnull dereferenceable(80) dereferenceable_or_null(80) ptr @malloc(i64 80)
; PTR-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %"a'mi", ptr align 1 %"pin'", i64 80, i1 false)
; PTR-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %pin, i64 80, i1 false)

; PTR: define internal void @diffecopyptr({{.*}}, { ptr, ptr } %tapeArg)
; PTR-NEXT: entry:
; PTR-NEXT:   %[[XCACHE:.+]] = extractvalue { ptr, ptr } %tapeArg, 1
; PTR-NEXT:   %"a'mi" = extractvalue { ptr, ptr } %tapeArg, 0
; PTR-NEXT:   br label %loop
