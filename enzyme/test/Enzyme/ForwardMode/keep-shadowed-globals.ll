; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme-keep-shadowed-globals,globalopt" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme-keep-shadowed-globals,globalopt,enzyme,globalopt" -S | FileCheck %s --check-prefix=AFTER; fi

; A global with a shadow that the program defines stays whole until Enzyme ran.
; GlobalOpt still replaces one without a shadow by a variable per field.

@heat = internal global { ptr, i64 } zeroinitializer, align 8
@heat_shadow = internal global { ptr, i64 } zeroinitializer, align 8
@other = internal global { ptr, i64 } zeroinitializer, align 8

@llvm.compiler.used = appending global [1 x ptr] [ptr @heat_shadow], section "llvm.metadata"

define void @set(ptr %p, i64 %n) {
entry:
  store ptr %p, ptr @heat, align 8
  store i64 %n, ptr getelementptr inbounds ({ ptr, i64 }, ptr @heat, i32 0, i32 1), align 8
  store ptr %p, ptr @other, align 8
  store i64 %n, ptr getelementptr inbounds ({ ptr, i64 }, ptr @other, i32 0, i32 1), align 8
  ret void
}

define i64 @get() {
entry:
  %a = load i64, ptr getelementptr inbounds ({ ptr, i64 }, ptr @heat, i32 0, i32 1), align 8
  %b = load i64, ptr getelementptr inbounds ({ ptr, i64 }, ptr @other, i32 0, i32 1), align 8
  %c = add i64 %a, %b
  ret i64 %c
}

; CHECK: @heat = internal global { ptr, i64 } zeroinitializer, align 8, !enzyme_shadow
; CHECK-NOT: @other =
; CHECK: @other.{{[0-9]+}} =
; CHECK: @llvm.compiler.used = appending global [2 x ptr]

; AFTER-NOT: @heat =
; AFTER: @heat.{{[0-9]+}} =
; AFTER: @llvm.compiler.used = appending global [1 x ptr] [ptr @heat_shadow]
