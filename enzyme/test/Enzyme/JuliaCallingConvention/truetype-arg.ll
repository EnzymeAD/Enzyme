; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-fixup-julia" -S | FileCheck %s --check-prefix=FIXUP; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-fixup-batched-julia" -S | FileCheck %s --check-prefix=BATCHED; fi

; Verify that FixupJuliaCallingConvention and FixupBatchedJuliaCallingConvention
; preserve "enzyme_truetype_id" on shifted arguments, drop it on split batched
; pointer-array arguments, and attach a single !enzyme_arg_truetype node.

define double @foo({ [2 x double], i64, ptr } "enzyme_truetype_id"="0" %agg, ptr "enzyme_sret"="test_type4" %sret) !enzyme_arg_truetype !0 {
entry:
  store { [2 x double], double, i64 } zeroinitializer, ptr %sret, align 8
  ret double 1.0
}

define void @bar([2 x ptr addrspace(11)] "enzyme_truetype_id"="1" %ptrs, { [2 x double], i64, ptr } "enzyme_truetype_id"="0" %agg) !enzyme_arg_truetype !2 {
entry:
  %p0 = extractvalue [2 x ptr addrspace(11)] %ptrs, 0
  store { [2 x double], i64, ptr } %agg, ptr addrspace(11) %p0, align 8
  ret void
}

!0 = !{!1}
!1 = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}
!2 = !{!1, !3}
!3 = !{!"Pointer", i64 0}

; FIXUP-LABEL: define void @foo(ptr noalias sret({ double, { [2 x double], double, i64 } }) %0, { [2 x double], i64, ptr } "enzyme_truetype_id"="0" %agg)
; FIXUP-SAME: !enzyme_arg_truetype ![[MD0:[0-9]+]]
; FIXUP-NOT: !enzyme_arg_truetype
; FIXUP: ret void

; BATCHED-LABEL: define void @bar(ptr addrspace(11) %ptrs.0, ptr addrspace(11) %ptrs.1, { [2 x double], i64, ptr } "enzyme_truetype_id"="0" %agg)
; BATCHED-SAME: !enzyme_arg_truetype ![[MD2:[0-9]+]]
; BATCHED-NOT: !enzyme_arg_truetype
; BATCHED: ret void

; FIXUP-DAG: ![[MD0]] = !{![[TT:[0-9]+]]}
; FIXUP-DAG: ![[TT]] = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}

; BATCHED-DAG: ![[MD2]] = !{![[BTT:[0-9]+]], ![[BPTR:[0-9]+]]}
; BATCHED-DAG: ![[BTT]] = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}
; BATCHED-DAG: ![[BPTR]] = !{!"Pointer", i64 0}
