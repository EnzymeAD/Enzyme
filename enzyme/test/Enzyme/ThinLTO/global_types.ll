; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-pack" -S | FileCheck %s --check-prefix=PACK; fi
; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-pack" -S | sed -e 's/^@blk_ = common global \[16 x i8\] zeroinitializer, align 8, !enzyme_type !0$/@blk_ = external global [16 x i8], align 8/' | %opt %newLoadEnzyme -passes="enzyme-thinlto-postlink" -S | FileCheck %s --check-prefix=POST; fi

; A Fortran COMMON block is a common global with an !enzyme_type. In a ThinLTO
; backend, the copy of a module whose copy does not prevail becomes a
; declaration without metadata (the sed above does what the backend does).
; The pre-link records the type, and the post-link gives it back.

@blk_ = common global [16 x i8] zeroinitializer, align 8, !enzyme_type !0
@ext_ = global [8 x i8] zeroinitializer, align 8, !enzyme_type !0

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}

; Only the interposable definition is recorded.
; PACK: !enzyme.thinlto.global_types = !{![[E:[0-9]+]]}
; PACK: ![[E]] = !{ptr @blk_, ![[T:[0-9]+]]}

; POST: @blk_ = external global [16 x i8], align 8, !enzyme_type ![[T:[0-9]+]]
; POST-NOT: enzyme.thinlto.global_types
; POST: ![[T]] = !{!"Unknown", i32 -1, ![[P:[0-9]+]]}
