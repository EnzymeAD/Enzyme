; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme -disable-output 2>&1 | FileCheck %s --check-prefix=LVL2; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -passes="enzyme" -disable-output 2>&1 | FileCheck %s --check-prefix=LVL2
; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme-no-type-error-level=3 -enzyme -disable-output 2>&1 | FileCheck %s --check-prefix=LVL3; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme-no-type-error-level=3 -passes="enzyme" -disable-output 2>&1 | FileCheck %s --check-prefix=LVL3
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme-no-type-error-level=1 -enzyme -disable-output 2>&1 | FileCheck %s --check-prefix=LVL1; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme-no-type-error-level=1 -passes="enzyme" -disable-output 2>&1 | FileCheck %s --check-prefix=LVL1
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme-no-type-error-level=0 -enzyme -disable-output 2>&1 | FileCheck %s --allow-empty --check-prefix=LVL0; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-strict-aliasing=0 -enzyme-no-type-error-level=0 -passes="enzyme" -disable-output 2>&1 | FileCheck %s --allow-empty --check-prefix=LVL0

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @__enzyme_autodiff(...)

define void @untyped_load_store(ptr %p) {
entry:
  %v = load i64, ptr %p, align 8
  %dst = getelementptr i64, ptr %p, i64 1
  store i64 %v, ptr %dst, align 8
  ret void
}

define void @caller_load_store(ptr %p, ptr %dp) {
entry:
  call void (...) @__enzyme_autodiff(ptr @untyped_load_store, metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret void
}

define void @untyped_copy(ptr %dst, ptr %src, i64 %n) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %n, i1 false)
  ret void
}

define void @caller_copy(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @untyped_copy, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %n)
  ret void
}

; Level 3: load/store and memcpy all emit errors.
; LVL3-DAG: error: {{.*}}Enzyme: Cannot deduce type of load
; LVL3-DAG: error: {{.*}}Enzyme: Cannot deduce type of store
; LVL3-DAG: error: {{.*}}Enzyme: Cannot deduce type of copy

; Level 2 (default): load/store warn, memcpy errors.
; LVL2-DAG: warning: {{.*}}Enzyme: Cannot deduce type of load
; LVL2-DAG: warning: {{.*}}Enzyme: Cannot deduce type of store
; LVL2-DAG: error: {{.*}}Enzyme: Cannot deduce type of copy

; Level 1: loose types enabled, all emit warnings and no errors.
; LVL1-DAG: warning: {{.*}}Enzyme: Cannot deduce type of load
; LVL1-DAG: warning: {{.*}}Enzyme: Cannot deduce type of store
; LVL1-DAG: warning: {{.*}}Enzyme: Cannot deduce type of copy
; LVL1-NOT: error:

; Level 0: loose types enabled, no warnings or errors.
; LVL0-NOT: Cannot deduce type
; LVL0-NOT: warning:
; LVL0-NOT: error:
