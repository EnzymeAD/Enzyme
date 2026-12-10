; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-global-activity=1 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Like split-loop-limit-layout.ll, but the inner trip count %n is computed
; before the loop nest (as after LICM). %n is cached outside of all loops, so
; the reverse pass reads it from the tape, and both passes allocate the cache
; of %v as one flat array.

@bounds = global [2 x i32] zeroinitializer
@g = global [64 x double] zeroinitializer

define void @f() {
entry:
  %lo = load i32, ptr @bounds, align 4
  %hi = load i32, ptr getelementptr inbounds (i8, ptr @bounds, i64 4), align 4
  %lo64 = sext i32 %lo to i64
  %hi64 = sext i32 %hi to i64
  %n = sub nsw i64 %hi64, %lo64
  br label %outer

outer:
  %j = phi i64 [ 0, %entry ], [ %j.next, %outer.latch ]
  %nonempty = icmp sgt i64 %n, -1
  br i1 %nonempty, label %inner, label %outer.latch

inner:
  %b = phi i64 [ 0, %outer ], [ %b.next, %inner ]
  %b.next = add nuw nsw i64 %b, 1
  %j8 = mul nsw i64 %j, 8
  %idx = add nsw i64 %j8, %b
  %p = getelementptr inbounds double, ptr @g, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %done = icmp eq i64 %b, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %j.next = add nuw nsw i64 %j, 1
  %more = icmp ult i64 %j.next, 2
  br i1 %more, label %outer, label %exit

exit:
  ret void
}

declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @caller() {
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @f)
  call void (ptr, ...) @__enzyme_reverse(ptr @f, ptr %tape)
  ret void
}

; CHECK: define internal ptr @augmented_f()
; CHECK: entry:
; CHECK: %v_malloccache = {{.*}}call {{.*}}ptr @malloc(i64 %mallocsize)
; CHECK: inner:
; CHECK: %[[off:.+]] = mul nuw nsw i64 %iv, %{{.+}}
; CHECK-NEXT: %[[i:.+]] = add nuw nsw i64 %iv1, %[[off]]
; CHECK-NEXT: %[[e1:.+]] = getelementptr inbounds [8 x i8], ptr %v_malloccache, i64 %[[i]]
; CHECK-NEXT: store double %v, ptr %[[e1]]

; CHECK: define internal void @diffef(ptr %tapeArg)
; CHECK-NOT: load ptr
; CHECK: invertinner:
; CHECK-NOT: load ptr
; CHECK: %[[base:.+]] = extractvalue { i64, ptr } %truetape, 1
; CHECK-NEXT: %[[off2:.+]] = mul nuw nsw i64 %"iv'ac.0", %{{.+}}
; CHECK-NEXT: %[[i2:.+]] = add nuw nsw i64 %"iv1'ac.1", %[[off2]]
; CHECK-NEXT: %[[e2:.+]] = getelementptr inbounds [8 x i8], ptr %[[base]], i64 %[[i2]]
; CHECK-NEXT: %{{.+}} = load double, ptr %[[e2]]
