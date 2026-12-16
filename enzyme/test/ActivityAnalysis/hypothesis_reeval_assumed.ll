; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=reeval_assumed -activity-analysis-inactive-args -S -o /dev/null | FileCheck %s; fi

; Nothing here is active: an allocation whose data pointer is stored into a
; second allocation, which is in turn stored somewhere unknown.
;
; The search for active loads and stores of %mem runs in a hypothesis that
; assumes %mem is active. It asks about %data, whose origin is %mem, and that
; registers %mem for re-evaluation once the atomic store is found constant. The
; hypotheses nested below that find the store constant, and importing them
; re-evaluates %mem within the hypothesis that assumes it active, where it is
; then found constant. The search must take that answer, instead of concluding
; from what it found that the assumed-active %mem is active.

declare ptr addrspace(10) @julia.gc_alloc_obj(ptr)

declare ptr @julia.pointer_from_objref(ptr addrspace(11)) memory(none)

define void @reeval_assumed() {
entry:
  %mem = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null)
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  %data = call ptr @julia.pointer_from_objref(ptr addrspace(11) %mem11)
  %arr = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null)
  %arr11 = addrspacecast ptr addrspace(10) %arr to ptr addrspace(11)
  store ptr %data, ptr addrspace(11) %arr11, align 8
  store atomic ptr addrspace(10) %arr, ptr addrspace(13) null release, align 8
  ret void
}

; CHECK: entry
; CHECK-NEXT:   %mem = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null): icv:1 ici:1
; CHECK-NEXT:   %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11): icv:1 ici:1
; CHECK-NEXT:   %data = call ptr @julia.pointer_from_objref(ptr addrspace(11) %mem11): icv:1 ici:1
; CHECK-NEXT:   %arr = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null): icv:1 ici:1
; CHECK-NEXT:   %arr11 = addrspacecast ptr addrspace(10) %arr to ptr addrspace(11): icv:1 ici:1
; CHECK-NEXT:   store ptr %data, ptr addrspace(11) %arr11, align 8: icv:1 ici:1
; CHECK-NEXT:   store atomic ptr addrspace(10) %arr, ptr addrspace(13) null release, align 8: icv:1 ici:1
; CHECK-NEXT:   ret void: icv:1 ici:1
