; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @open copies the memory its argument points to into a local buffer and
; hands the buffer to the flang runtime, as an OPEN of a file whose name is a
; dummy argument does. The runtime may write what the pointers in the buffer
; point to. @names_ holds no pointers, so passing it to @open writes nothing
; of it and the reverse pass reloads it. @table holds a pointer, which the
; copy takes along, so the value loaded from what it points to is cached.

@names_ = global [16 x i8] zeroinitializer, !enzyme_type !0
@table = global ptr @cell
@cell = global i64 3

define void @open(ptr %name) {
entry:
  %buffer = alloca [16 x i8]
  call void @llvm.memcpy.p0.p0.i64(ptr %buffer, ptr %name, i64 16, i1 false)
  %cookie = call ptr @_FortranAioBeginOpenUnit(i32 1, ptr null, i32 0)
  %ok = call i1 @_FortranAioSetFile(ptr %cookie, ptr %buffer, i64 16)
  %status = call i32 @_FortranAioEndIoStatement(ptr %cookie)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare ptr @_FortranAioBeginOpenUnit(i32, ptr, i32)
declare i1 @_FortranAioSetFile(ptr, ptr, i64)
declare i32 @_FortranAioEndIoStatement(ptr)

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %count = load i64, ptr @names_
  %scale = sitofp i64 %count to double
  %held = load i64, ptr @cell
  %factor = sitofp i64 %held to double
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %m = fmul double %xv, %scale
  %m2 = fmul double %m, %factor
  call void @open(ptr @names_)
  call void @open(ptr @table)
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %m2, ptr %yp
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, i64 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Integer"}

; CHECK: define internal void @diffef(
; CHECK-COUNT-1: !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: store double %factor, ptr {{.*}}!invariant.group
; CHECK: invertloop:
; CHECK: %count_unwrap = load i64, ptr @names_
