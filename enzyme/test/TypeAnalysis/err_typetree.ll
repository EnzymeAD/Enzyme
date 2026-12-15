; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=bad_parse -disable-output 2>&1 | FileCheck %s --check-prefix=PARSE; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=bad_parse -disable-output 2>&1 | FileCheck %s --check-prefix=PARSE
; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=bad_atomicrmw -disable-output 2>&1 | FileCheck %s --check-prefix=ATOMIC; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=bad_atomicrmw -disable-output 2>&1 | FileCheck %s --check-prefix=ATOMIC

; Verify that TypeTree parsing errors and atomicrmw xchg TypeTree merge
; conflicts report structured errors rather than crashing on assertions.

declare void @use(ptr "enzyme_type"="{[bad]:Integer}")

define void @bad_parse(ptr %p) {
entry:
  call void @use(ptr %p)
  ret void
}

define i64 @bad_atomicrmw(ptr %p, i64 %v) {
entry:
  %old = atomicrmw xchg ptr %p, i64 %v seq_cst, align 8
  %as_ptr = inttoptr i64 %old to ptr
  %ld = load i64, ptr %as_ptr, align 8
  ret i64 %ld
}

; PARSE: LLVM ERROR: Malformed TypeTree string (expected integer offset): {[bad]:Integer}
; PARSE-NOT: Assertion

; ATOMIC: error: {{.*}}in function bad_atomicrmw{{.*}}Enzyme:
; ATOMIC: Illegal visitAtomicRMWInst::orIn
; ATOMIC-NOT: Assertion
