; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=union_inst -S -o /dev/null | FileCheck %s --check-prefix=INST; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=union_arg -S -o /dev/null | FileCheck %s --check-prefix=ARG; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=hoisted_cast -S -o /dev/null | FileCheck %s --check-prefix=HOIST; fi

declare ptr addrspace(10) @julia.typeof(ptr addrspace(10))
declare ptr addrspace(10) @make_union()
declare ptr addrspace(10) @alloc_box_any()
declare ptr addrspace(10) @alloc_box_f64()

; A union-split value inspected by @julia.typeof may have different concrete
; inner types in mutually exclusive branches; do not back-propagate one
; branch's pointee type across branches under default strict aliasing.
define void @union_inst(ptr addrspace(10) %ty_f64) {
entry:
  %v = call nonnull "enzyme_type"="{[-1]:Pointer}" ptr addrspace(10) @make_union()
  %t = call "enzyme_type"="{[-1]:Pointer}" ptr addrspace(10) @julia.typeof(ptr addrspace(10) %v)
  %is_f64 = icmp eq ptr addrspace(10) %t, %ty_f64
  br i1 %is_f64, label %branch_f64, label %branch_any

branch_any:
  %box_any = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Pointer}" ptr addrspace(10) @alloc_box_any()
  %p_any = addrspacecast ptr addrspace(10) %box_any to ptr addrspace(11)
  store ptr addrspace(10) %v, ptr addrspace(11) %p_any, align 8
  ret void

branch_f64:
  %box_f64 = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double}" ptr addrspace(10) @alloc_box_f64()
  %p_f64 = addrspacecast ptr addrspace(10) %box_f64 to ptr addrspace(11)
  store ptr addrspace(10) %v, ptr addrspace(11) %p_f64, align 8
  ret void
}

define void @union_arg(ptr addrspace(10) %v, ptr addrspace(10) %ty_f64) {
entry:
  %t = call "enzyme_type"="{[-1]:Pointer}" ptr addrspace(10) @julia.typeof(ptr addrspace(10) %v)
  %is_f64 = icmp eq ptr addrspace(10) %t, %ty_f64
  br i1 %is_f64, label %branch_f64, label %branch_any

branch_any:
  %box_any = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Pointer}" ptr addrspace(10) @alloc_box_any()
  %p_any = addrspacecast ptr addrspace(10) %box_any to ptr addrspace(11)
  store ptr addrspace(10) %v, ptr addrspace(11) %p_any, align 8
  ret void

branch_f64:
  %box_f64 = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double}" ptr addrspace(10) @alloc_box_f64()
  %p_f64 = addrspacecast ptr addrspace(10) %box_f64 to ptr addrspace(11)
  store ptr addrspace(10) %v, ptr addrspace(11) %p_f64, align 8
  ret void
}

; A cast hoisted above the @julia.typeof check is also shared across branches
; and must not receive non-post-dominating updates from either branch.
define void @hoisted_cast(ptr addrspace(10) %v, ptr addrspace(10) %ty_f64) {
entry:
  %cast = addrspacecast ptr addrspace(10) %v to ptr addrspace(11)
  %t = call "enzyme_type"="{[-1]:Pointer}" ptr addrspace(10) @julia.typeof(ptr addrspace(10) %v)
  %is_f64 = icmp eq ptr addrspace(10) %t, %ty_f64
  br i1 %is_f64, label %branch_f64, label %branch_int

branch_f64:
  store double 0.0, ptr addrspace(11) %cast, align 8
  ret void

branch_int:
  store i64 0, ptr addrspace(11) %cast, align 8
  ret void
}

; INST: union_inst - {} |{[-1]:Pointer}:{}
; INST: %v = call nonnull "enzyme_type"="{[-1]:Pointer}" ptr addrspace(10) @make_union(): {[-1]:Pointer}
; INST: branch_any
; INST:   %p_any = addrspacecast ptr addrspace(10) %box_any to ptr addrspace(11): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Pointer}
; INST: branch_f64
; INST:   %p_f64 = addrspacecast ptr addrspace(10) %box_f64 to ptr addrspace(11): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double}

; ARG: union_arg - {} |{[-1]:Pointer}:{} {[-1]:Pointer}:{}
; ARG: ptr addrspace(10) %v: {[-1]:Pointer}
; ARG: branch_any
; ARG:   %p_any = addrspacecast ptr addrspace(10) %box_any to ptr addrspace(11): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Pointer}
; ARG: branch_f64
; ARG:   %p_f64 = addrspacecast ptr addrspace(10) %box_f64 to ptr addrspace(11): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double}

; HOIST: hoisted_cast - {} |{[-1]:Pointer}:{} {[-1]:Pointer}:{}
; HOIST: ptr addrspace(10) %v: {[-1]:Pointer}
; HOIST: %cast = addrspacecast ptr addrspace(10) %v to ptr addrspace(11): {[-1]:Pointer}
