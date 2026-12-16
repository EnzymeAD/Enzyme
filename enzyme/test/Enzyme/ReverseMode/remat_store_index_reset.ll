; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-global-activity=1 -S | FileCheck %s; fi

; The address of a store that is replayed in the reverse pass is needed there,
; also while the allocation it writes to is not yet known to be rematerialized:
; the min cut asks before that is decided. Here the store into %igen is
; replayed with an index read into %iptr, and %iptr is written again afterwards.
; Reduced from MITgcm's ctrl_map_ini_genarr.F:
;   READ(...) iPtr; if (iPtr > 0) igen(iPtr) = 0 else if (igen(1) > 0) iPtr = 0

declare void @__enzyme_autodiff(...)

declare i1 @_FortranAioInputInteger(ptr, ptr, i32)

define internal void @set_ptrs(ptr %cookie) {
entry:
  %iptr = alloca i32, align 4
  %igen = alloca [1 x i32], align 4
  %ok = call i1 @_FortranAioInputInteger(ptr %cookie, ptr %iptr, i32 4) #0
  %i = load i32, ptr %iptr, align 4
  %valid = icmp sgt i32 %i, 0
  br i1 %valid, label %set, label %use

set:
  %idx = zext i32 %i to i64
  %p = getelementptr [4 x i8], ptr %igen, i64 %idx
  store i32 0, ptr %p, align 4
  br label %exit

use:
  %g = load i32, ptr %igen, align 4
  %has = icmp sgt i32 %g, 0
  br i1 %has, label %reset, label %exit

reset:
  store i32 0, ptr %iptr, align 4
  br label %exit

exit:
  ret void
}

define void @outer_ptrs(ptr %x, ptr %y, ptr %cookie) {
  call void @set_ptrs(ptr %cookie)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %y, align 8
  ret void
}

define void @test_ptrs(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %cookie) {
  call void (...) @__enzyme_autodiff(ptr @outer_ptrs, ptr %x, ptr %dx, ptr %y, ptr %dy, metadata !"enzyme_const", ptr %cookie)
  ret void
}

; The augmented forward pass hands the index it read to the reverse pass, which
; replays igen_ptr(iPtr) = 0 with it.
; CHECK: define internal i32 @augmented_set_ptrs(ptr %cookie)
; CHECK:   call i1 @_FortranAioInputInteger(ptr %cookie, ptr [[IPTR:%.+]], i32 4)
; CHECK-NEXT:   [[I:%.+]] = load i32, ptr [[IPTR]], align 4
; CHECK:   ret i32 [[I]]
; CHECK: define internal void @diffeset_ptrs(ptr %cookie, i32 [[TI:%.+]])
; CHECK-NEXT: entry:
; CHECK-NEXT:   [[IGEN:%.+]] = alloca [1 x i32], i64 1, align 4
; CHECK:   [[IDX:%.+]] = zext i32 [[TI]] to i64
; CHECK-NEXT:   [[P:%.+]] = getelementptr [4 x i8], ptr [[IGEN]], i64 [[IDX]]
; CHECK-NEXT:   store i32 0, ptr [[P]], align 4

attributes #0 = { "enzyme_inactive" }
