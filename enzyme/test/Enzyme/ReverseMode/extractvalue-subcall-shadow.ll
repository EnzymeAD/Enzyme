; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; When an active subcall's primal return is unused and its augmented call
; returns the shadow aggregate directly, originalToNewFn[&call] and
; invertedPointers[&call] both hold the augmented call. invertPointerM on an
; ExtractValueInst of that call must still extract from the shadow aggregate
; rather than reusing the dead primal ExtractValueInst (or its placeholder).

@.fmt1 = private unnamed_addr constant [6 x i8] c"%.2f\0A\00", align 1
@.fmt2 = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00", align 1

declare void @abort() noreturn
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff_void(...)

define void @throw_err() noinline noreturn {
entry:
  call void @abort()
  unreachable
}

define { ptr, double } @g_ptr(ptr %x) noinline {
entry:
  %v0 = insertvalue { ptr, double } undef, ptr %x, 0
  %v1 = insertvalue { ptr, double } %v0, double 1.000000e+00, 1
  ret { ptr, double } %v1
}

define { ptr, ptr } @g_two_ptrs(ptr %x, ptr %y) noinline {
entry:
  %v0 = insertvalue { ptr, ptr } undef, ptr %x, 0
  %v1 = insertvalue { ptr, ptr } %v0, ptr %y, 1
  ret { ptr, ptr } %v1
}

; Case 1: extractvalue and load in the same successor block (visitLoadInst runs
; before visitExtractValueInst, so newi is still the dead primal extractvalue).
define double @f_same_bb(ptr %x, i64 %len) {
top:
  %s = call { ptr, double } @g_ptr(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %p = extractvalue { ptr, double } %s, 0
  %v = load double, ptr %p, align 8
  ret double %v
}

; Case 2: extractvalue in an intermediate block visited before the load block
; (visitExtractValueInst already replaced newi with a fictitious PHI).
define double @f_split_bb(ptr %x, i64 %len, i1 %c) {
top:
  %s = call { ptr, double } @g_ptr(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %mid

err:
  call void @throw_err()
  unreachable

mid:
  %p = extractvalue { ptr, double } %s, 0
  %unused = extractvalue { ptr, double } %s, 1
  br i1 %c, label %err, label %cont

cont:
  %v = load double, ptr %p, align 8
  ret double %v
}

; Case 3: multiple fields extracted from the same unused-primal-return subcall.
define double @f_two_ptrs(ptr %x, ptr %y, i64 %len) {
top:
  %s = call { ptr, ptr } @g_two_ptrs(ptr %x, ptr %y)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %px = extractvalue { ptr, ptr } %s, 0
  %py = extractvalue { ptr, ptr } %s, 1
  %vx = load double, ptr %px, align 8
  %vy = load double, ptr %py, align 8
  %vy2 = fmul double %vy, 2.000000e+00
  %r = fadd double %vx, %vy2
  ret double %r
}

define void @test_same_bb(ptr %x, ptr %dx, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_same_bb, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %len)
  ret void
}

define void @test_split_bb(ptr %x, ptr %dx, i64 %len, i1 %c) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_split_bb, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %len, i1 %c)
  ret void
}

define void @test_two_ptrs(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_two_ptrs, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, i64 %len)
  ret void
}

define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %y = alloca double, align 8
  %dy = alloca double, align 8
  store double 3.000000e+00, ptr %x, align 8
  store double 5.000000e+00, ptr %y, align 8

  store double 0.000000e+00, ptr %dx, align 8
  call void @test_same_bb(ptr %x, ptr %dx, i64 1)
  %r1 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt1, double %r1)

  store double 0.000000e+00, ptr %dx, align 8
  call void @test_split_bb(ptr %x, ptr %dx, i64 1, i1 false)
  %r2 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt1, double %r2)

  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %dy, align 8
  call void @test_two_ptrs(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 1)
  %r3 = load double, ptr %dx, align 8
  %r4 = load double, ptr %dy, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %r3, double %r4)

  ret i32 0
}

; CHECK-LABEL: define internal void @diffef_same_bb(
; CHECK:   %[[AUG:.+]] = call { ptr, double } @augmented_g_ptr(ptr %x, ptr %"x'")
; CHECK:   %[[SHAD:.+]] = extractvalue { ptr, double } %[[AUG]], 0
; CHECK:   %[[LD:.+]] = load double, ptr %[[SHAD]], align 8
; CHECK:   %[[ADD:.+]] = fadd fast double %[[LD]], %differeturn
; CHECK:   store double %[[ADD]], ptr %[[SHAD]], align 8

; CHECK-LABEL: define internal void @diffef_split_bb(
; CHECK:   %[[AUG:.+]] = call { ptr, double } @augmented_g_ptr(ptr %x, ptr %"x'")
; CHECK:   %[[SHAD:.+]] = extractvalue { ptr, double } %[[AUG]], 0
; CHECK:   %[[LD:.+]] = load double, ptr %[[SHAD]], align 8
; CHECK:   %[[ADD:.+]] = fadd fast double %[[LD]], %differeturn
; CHECK:   store double %[[ADD]], ptr %[[SHAD]], align 8

; CHECK-LABEL: define internal void @diffef_two_ptrs(
; CHECK:   %[[AUG:.+]] = call { ptr, ptr } @augmented_g_two_ptrs(ptr %x, ptr %"x'", ptr %y, ptr %"y'")
; CHECK-DAG:   %[[SHAD0:.+]] = extractvalue { ptr, ptr } %[[AUG]], 0
; CHECK-DAG:   %[[SHAD1:.+]] = extractvalue { ptr, ptr } %[[AUG]], 1
; CHECK:   load double, ptr %[[SHAD1]], align 8
; CHECK:   store double {{.*}}, ptr %[[SHAD1]], align 8
; CHECK:   load double, ptr %[[SHAD0]], align 8
; CHECK:   store double {{.*}}, ptr %[[SHAD0]], align 8

; EVAL: 1.00
; EVAL-NEXT: 1.00
; EVAL-NEXT: 1.00 2.00
