; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=gep_phi_load -o /dev/null | FileCheck %s --check-prefix=LOAD; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=gep_phi_load -S -o /dev/null | FileCheck %s --check-prefix=LOAD
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=gep_phi_store -o /dev/null | FileCheck %s --check-prefix=STORE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=gep_phi_store -S -o /dev/null | FileCheck %s --check-prefix=STORE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=gep_phi_atomicrmw_monotonic -o /dev/null | FileCheck %s --check-prefix=ATOMIC; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=gep_phi_atomicrmw_monotonic -S -o /dev/null | FileCheck %s --check-prefix=ATOMIC
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=ptr_from_objref_store -o /dev/null | FileCheck %s --check-prefix=OBJREF; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=ptr_from_objref_store -S -o /dev/null | FileCheck %s --check-prefix=OBJREF
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=gep_phi_store_aliasing -o /dev/null | FileCheck %s --check-prefix=ALIAS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=gep_phi_store_aliasing -S -o /dev/null | FileCheck %s --check-prefix=ALIAS

@empty_f64 = external addrspace(10) global { i64, double }
@empty_f64_as0 = external global { i64, double }

declare noalias ptr @custom_alloc(i64)
declare noalias ptr addrspace(10) @gc_alloc(i64)
declare ptr @julia.pointer_from_objref(ptr addrspace(11)) readnone
declare void @escape(ptr) readonly

; Case 1: A load through gep(addrspacecast(phi(gc_alloc, global))) must not
; alias an unrelated active-written allocation %buf.
define double @gep_phi_load(i1 %cond, double %x) {
entry:
  %buf = call noalias ptr @custom_alloc(i64 8)
  store double %x, ptr %buf, align 8
  br i1 %cond, label %other_alloc, label %merge

other_alloc:
  %other_mem = call noalias ptr addrspace(10) @gc_alloc(i64 16)
  br label %merge

merge:
  %phi = phi ptr addrspace(10) [ %other_mem, %other_alloc ], [ @empty_f64, %entry ]
  %asc = addrspacecast ptr addrspace(10) %phi to ptr addrspace(11)
  %data_ptr = getelementptr inbounds { i64, double }, ptr addrspace(11) %asc, i64 0, i32 1
  %val = load double, ptr addrspace(11) %data_ptr, align 8
  ret double %val
}

; Case 2: A store of an active value through gep(phi(other_alloc, global)) must
; not alias an unrelated allocation %buf.
define double @gep_phi_store(i1 %cond, double %x) {
entry:
  %buf = call noalias ptr @custom_alloc(i64 8)
  store double 1.000000e+00, ptr %buf, align 8
  br i1 %cond, label %other_alloc, label %merge

other_alloc:
  %other_mem = call noalias ptr @custom_alloc(i64 16)
  br label %merge

merge:
  %phi = phi ptr [ %other_mem, %other_alloc ], [ @empty_f64_as0, %entry ]
  %data_ptr = getelementptr inbounds { i64, double }, ptr %phi, i64 0, i32 1
  store double %x, ptr %data_ptr, align 8
  %val = load double, ptr %buf, align 8
  ret double %val
}

; Case 3: A monotonic atomicrmw of an active value through
; gep(addrspacecast(phi(gc_alloc, global))) must not alias %buf.
define double @gep_phi_atomicrmw_monotonic(i1 %cond, double %x) {
entry:
  %buf = call noalias ptr @custom_alloc(i64 8)
  store double 1.000000e+00, ptr %buf, align 8
  br i1 %cond, label %other_alloc, label %merge

other_alloc:
  %other_mem = call noalias ptr addrspace(10) @gc_alloc(i64 16)
  br label %merge

merge:
  %phi = phi ptr addrspace(10) [ %other_mem, %other_alloc ], [ @empty_f64, %entry ]
  %asc = addrspacecast ptr addrspace(10) %phi to ptr addrspace(11)
  %data_ptr = getelementptr inbounds { i64, double }, ptr addrspace(11) %asc, i64 0, i32 1
  %old = atomicrmw fadd ptr addrspace(11) %data_ptr, double %x monotonic, align 8
  %val = load double, ptr %buf, align 8
  ret double %val
}

; Case 4: A store through an Enzyme-recognized pointer wrapper
; (julia.pointer_from_objref) of a distinct allocation must not alias an
; escaped allocation %buf.
define double @ptr_from_objref_store(double %x) {
entry:
  %buf = call noalias ptr @custom_alloc(i64 8)
  call void @escape(ptr %buf)
  store double 1.000000e+00, ptr %buf, align 8
  %other_mem = call noalias ptr addrspace(10) @gc_alloc(i64 16)
  %asc = addrspacecast ptr addrspace(10) %other_mem to ptr addrspace(11)
  %raw = call ptr @julia.pointer_from_objref(ptr addrspace(11) %asc)
  store double %x, ptr %raw, align 8
  %val = load double, ptr %buf, align 8
  ret double %val
}

; Case 5 (soundness): When one arm of the PHI actually is %buf, the store
; through gep(phi(%buf, global)) DOES alias %buf and must keep %buf active.
define double @gep_phi_store_aliasing(i1 %cond, double %x) {
entry:
  %buf = call noalias ptr @custom_alloc(i64 16)
  %buf_f64 = getelementptr inbounds { i64, double }, ptr %buf, i64 0, i32 1
  store double 1.000000e+00, ptr %buf_f64, align 8
  br i1 %cond, label %merge, label %other_branch

other_branch:
  br label %merge

merge:
  %phi = phi ptr [ %buf, %entry ], [ @empty_f64_as0, %other_branch ]
  %data_ptr = getelementptr inbounds { i64, double }, ptr %phi, i64 0, i32 1
  store double %x, ptr %data_ptr, align 8
  %val = load double, ptr %buf_f64, align 8
  ret double %val
}

; LOAD: %buf = call noalias ptr @custom_alloc(i64 8): icv:1 ici:1
; LOAD: %val = load double, ptr addrspace(11) %data_ptr, align 8: icv:0 ici:0

; STORE: %buf = call noalias ptr @custom_alloc(i64 8): icv:1 ici:1
; STORE: %val = load double, ptr %buf, align 8: icv:1 ici:1

; ATOMIC: %buf = call noalias ptr @custom_alloc(i64 8): icv:1 ici:1
; ATOMIC: %val = load double, ptr %buf, align 8: icv:1 ici:1

; OBJREF: %buf = call noalias ptr @custom_alloc(i64 8): icv:1 ici:1
; OBJREF: %val = load double, ptr %buf, align 8: icv:1 ici:1

; ALIAS: %buf = call noalias ptr @custom_alloc(i64 16): icv:0 ici:1
; ALIAS: %val = load double, ptr %buf_f64, align 8: icv:0 ici:0
