; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -opaque-pointers -simple-gvn -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -opaque-pointers -passes="simple-gvn" -S | FileCheck %s

; A pointer that is called is the callee operand of the call, not an argument.

define i32 @test_callee_use(ptr noalias %fn) {
entry:
  %val = load i32, ptr %fn, align 4
  %res = call i32 %fn(i32 %val)
  ret i32 %res
}

; CHECK: define i32 @test_callee_use(ptr noalias %fn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %val = load i32, ptr %fn, align 4
; CHECK-NEXT:   %res = call i32 %fn(i32 %val)
; CHECK-NEXT:   ret i32 %res
