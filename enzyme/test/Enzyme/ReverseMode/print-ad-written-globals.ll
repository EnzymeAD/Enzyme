; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-ad-written-globals" -enzyme-ad-written-roots=step -disable-output | FileCheck %s; fi

; The bytes of globals that @step, and what it calls, may write: what a
; checkpoint of one call of @step must save. @step writes element 1 of @state
; and @helper element 3; @table at an index only known at run time; @params is
; only read by @step, and written only by @init, which @step does not reach.

@state = global [4 x double] zeroinitializer
@params = global [4 x double] zeroinitializer
@table = global [8 x i64] zeroinitializer

define void @init() {
entry:
  store double 1.0, ptr @params
  ret void
}

define void @helper(double %v) {
entry:
  %q = getelementptr inbounds [4 x double], ptr @state, i64 0, i64 3
  store double %v, ptr %q
  ret void
}

define void @step(i64 %i) {
entry:
  %p = load double, ptr @params
  %q = getelementptr inbounds [4 x double], ptr @state, i64 0, i64 1
  store double %p, ptr %q
  call void @helper(double %p)
  %t = getelementptr inbounds [8 x i64], ptr @table, i64 0, i64 %i
  store i64 1, ptr %t
  ret void
}

; CHECK-NOT: params
; CHECK: written state 32 8 16 24 32
; CHECK-NEXT: written table 64 all
; CHECK-NOT: params
