; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=BOTH
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=1024 -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=OVERRIDE

; Verify that enzyme_max_tape_fields configures large-tape spilling per AD call
; and separates AugmentedCacheKey / ReverseCacheKey entries in the same module.
;
; @dcaller_heap passes enzyme_max_tape_fields=1024 (heap-spilled tape pointer),
; while @dcaller_val passes enzyme_max_tape_fields=-1 (by-value tape struct).
; @dsplit_heap does the same in split mode (augmentsize / augmentfwd / reverse).

declare <640 x double> @llvm.sin.v640f64(<640 x double>)

define void @big(ptr %x) {
entry:
  %p = getelementptr inbounds double, ptr %x, i64 640
  %a = load <640 x double>, ptr %x, align 8
  %b = load <640 x double>, ptr %p, align 8
  %sa = call <640 x double> @llvm.sin.v640f64(<640 x double> %a)
  %sb = call <640 x double> @llvm.sin.v640f64(<640 x double> %b)
  store <640 x double> %sa, ptr %x, align 8
  store <640 x double> %sb, ptr %p, align 8
  ret void
}

define void @caller(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  call void @big(ptr %x)
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define void @dcaller_heap(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_max_tape_fields", i64 1024, ptr %x, ptr %dx, i64 %n)
  ret void
}

define void @dcaller_val(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_max_tape_fields", i64 -1, ptr %x, ptr %dx, i64 %n)
  ret void
}

define void @dsplit_heap(ptr %x, ptr %dx) {
entry:
  %size = call i64 (...) @__enzyme_augmentsize(ptr @big, metadata !"enzyme_max_tape_fields", i64 1024, metadata !"enzyme_dup")
  %cache = alloca i8, i64 %size, align 16
  call void (...) @__enzyme_augmentfwd(ptr @big, metadata !"enzyme_max_tape_fields", i64 1024, metadata !"enzyme_allocated", i64 %size, metadata !"enzyme_tape", ptr %cache, ptr %x, ptr %dx)
  call void (...) @__enzyme_reverse(ptr @big, metadata !"enzyme_max_tape_fields", i64 1024, metadata !"enzyme_allocated", i64 %size, metadata !"enzyme_tape", ptr %cache, ptr %x, ptr %dx)
  ret void
}

declare void @__enzyme_autodiff(...)
declare i64 @__enzyme_augmentsize(...)
declare void @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; BOTH: define void @dcaller_heap(
; BOTH-NEXT: entry:
; BOTH-NEXT: call void @diffecaller(
; BOTH: define void @dcaller_val(
; BOTH-NEXT: entry:
; BOTH-NEXT: call void @diffecaller.1(
; BOTH: define void @dsplit_heap(
; BOTH-NEXT: entry:
; BOTH-NEXT: %cache = alloca i8, i64 8, align 16
; BOTH: call ptr @augmented_big(
; BOTH: call void @diffebig(ptr %x, ptr %dx, ptr

; BOTH: define internal ptr @augmented_big(ptr {{.*}}%x, ptr {{.*}}%"x'")
; BOTH: call {{.*}}ptr @malloc(
; BOTH: ret ptr

; BOTH: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr %tapeArg)
; BOTH: load { <640 x double>, <640 x double> }, ptr %tapeArg
; BOTH: call void @free(ptr nonnull %tapeArg)

; BOTH: define internal { <640 x double>, <640 x double> } @augmented_big.2(ptr {{.*}}%x, ptr {{.*}}%"x'")
; BOTH: ret { <640 x double>, <640 x double> }

; BOTH: define internal void @diffebig.3(ptr {{.*}}%x, ptr {{.*}}%"x'", { <640 x double>, <640 x double> } %tapeArg)

; Even when -enzyme-max-tape-fields=1024 is set globally, @dcaller_val's
; explicit enzyme_max_tape_fields=-1 keeps by-value tapes.
; OVERRIDE: define internal ptr @augmented_big(ptr {{.*}}%x, ptr {{.*}}%"x'")
; OVERRIDE: define internal { <640 x double>, <640 x double> } @augmented_big.2(ptr {{.*}}%x, ptr {{.*}}%"x'")
