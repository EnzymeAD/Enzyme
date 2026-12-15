; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=const_readonly_roots -activity-analysis-inactive-args -activity-analysis-duplicated-ret -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=const_readonly_roots -activity-analysis-inactive-args -activity-analysis-duplicated-ret -S -o /dev/null | FileCheck %s

; Julia 1.12 passes the GC roots of a struct argument in a stack slot, which the
; callee only reads. Here the slot holds a pointer taken from the constant
; argument, so the slot is constant.
;
; The return roots are analyzed first, and that asks about %argroots while
; assuming %retroots is active. The first answer is that %argroots is active,
; because the stored %xdata is not yet known to be constant. %xdata is then
; found constant in a hypothesis for %argroots, and importing what that
; hypothesis found must re-evaluate %argroots.

declare void @callee(ptr noalias nocapture writeonly sret({ ptr, i32 }), ptr noalias nocapture writeonly "enzymejl_returnRoots"="1", ptr nocapture readonly)

define { ptr, i32 } @const_readonly_roots({ ptr, i32 } %x) {
entry:
  %sret = alloca { ptr, i32 }, align 8
  %retroots = alloca ptr, align 8
  %argroots = alloca ptr, align 8
  %xdata = extractvalue { ptr, i32 } %x, 0
  store i64 0, ptr %argroots, align 8
  store i64 0, ptr %retroots, align 8
  store ptr %xdata, ptr %argroots, align 8
  call void @callee(ptr noalias nocapture writeonly sret({ ptr, i32 }) %sret, ptr noalias nocapture writeonly "enzymejl_returnRoots"="1" %retroots, ptr nocapture readonly %argroots)
  %res = load ptr, ptr %retroots, align 8
  %tag.ptr = getelementptr inbounds { ptr, i32 }, ptr %sret, i64 0, i32 1
  %tag = load i32, ptr %tag.ptr, align 4
  %agg0 = insertvalue { ptr, i32 } undef, i32 %tag, 1
  %agg1 = insertvalue { ptr, i32 } %agg0, ptr %res, 0
  ret { ptr, i32 } %agg1
}

; CHECK: { ptr, i32 } %x: icv:1
; CHECK-NEXT: entry
; CHECK-NEXT:   %sret = alloca { ptr, i32 }, align 8: icv:0 ici:1
; CHECK-NEXT:   %retroots = alloca ptr, align 8: icv:0 ici:1
; CHECK-NEXT:   %argroots = alloca ptr, align 8: icv:1 ici:1
; CHECK-NEXT:   %xdata = extractvalue { ptr, i32 } %x, 0: icv:1 ici:1
; CHECK-NEXT:   store i64 0, ptr %argroots, align 8: icv:1 ici:1
; CHECK-NEXT:   store i64 0, ptr %retroots, align 8: icv:1 ici:1
; CHECK-NEXT:   store ptr %xdata, ptr %argroots, align 8: icv:1 ici:1
; CHECK-NEXT:   call void @callee(ptr noalias nocapture writeonly sret({ ptr, i32 }) %sret, ptr noalias nocapture writeonly "enzymejl_returnRoots"="1" %retroots, ptr nocapture readonly %argroots): icv:1 ici:0
; CHECK-NEXT:   %res = load ptr, ptr %retroots, align 8: icv:0 ici:{{[01]}}
