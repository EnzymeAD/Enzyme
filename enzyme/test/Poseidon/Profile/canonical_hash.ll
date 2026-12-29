; DEFINE: %{v} =
; DEFINE: %{module} = cat %t/%{v}.ll %t/site.ll
; DEFINE: %{opt} = %opt %loadPipeline -passes="default<O0>" -poseidon-profile-use=%S/../Inputs/canonical_hash -poseidon-tau=1e-6 \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-enable-algebraic=false -poseidon-cache=%t/c -disable-output
; RUN: rm -rf %t && split-file %s %t
; REDEFINE: %{v} = recorded
; RUN: %{module} | %{opt} 2>&1 | FileCheck --check-prefix=SAME --allow-empty %s
; REDEFINE: %{v} = edited
; RUN: %{module} | %{opt} 2>&1 | count 0
; REDEFINE: %{v} = memory
; RUN: %{module} | %{opt} 2>&1 | count 0
; REDEFINE: %{v} = argument
; RUN: %{module} | not %{opt} 2>&1 | FileCheck %s
; REDEFINE: %{v} = constant
; RUN: %{module} | not %{opt} 2>&1 | FileCheck %s
; REDEFINE: %{v} = operation
; RUN: %{module} | not %{opt} 2>&1 | FileCheck %s
; REDEFINE: %{v} = element
; RUN: %{module} | not %{opt} 2>&1 | FileCheck %s
; REDEFINE: %{v} = array
; RUN: %{module} | not %{opt} 2>&1 | FileCheck %s

; A profile, here of (x[0] + y) * z, is refused once an operation takes another
; operand: an argument, a constant, another operation, another element or
; another array. It holds after an edit that leaves the operations and their
; operands as they were, and for the unoptimized body. It was recorded with
; x[0] = 0.3, y = 0.6 and z = 1.7.

; SAME-NOT: {{.}}
; CHECK: Poseidon: the profile of preprocess_f_poseidon_body was recorded against a different canonical form

;--- site.ll
@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [4 x i8] c"f.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @f, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

attributes #0 = { "target-cpu"="x86-64" }

;--- recorded.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %v = load double, ptr %x
  %add = fadd double %v, %y
  %mul = fmul double %add, %z
  store double %mul, ptr %out
  ret void
}

;--- edited.ll
define void @f(ptr %in, double %offset, double %scale, ptr %result, ptr %calls) #0 {
  %n = load i32, ptr %calls
  %inc = add i32 %n, 1
  store i32 %inc, ptr %calls
  %first = load double, ptr %in
  %sum = fadd double %offset, %first
  %product = fmul double %scale, %sum
  store double %product, ptr %result
  ret void
}

;--- memory.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
entry:
  %x.addr = alloca ptr
  %y.addr = alloca double
  %z.addr = alloca double
  %out.addr = alloca ptr
  store ptr %x, ptr %x.addr
  store double %y, ptr %y.addr
  store double %z, ptr %z.addr
  store ptr %out, ptr %out.addr
  %0 = load ptr, ptr %x.addr
  %p = getelementptr inbounds double, ptr %0, i64 0
  %1 = load double, ptr %p
  %2 = load double, ptr %y.addr
  %add = fadd double %1, %2
  %3 = load double, ptr %z.addr
  %mul = fmul double %add, %3
  %4 = load ptr, ptr %out.addr
  store double %mul, ptr %4
  ret void
}

;--- argument.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %v = load double, ptr %x
  %add = fadd double %v, %z
  %mul = fmul double %add, %y
  store double %mul, ptr %out
  ret void
}

;--- constant.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %v = load double, ptr %x
  %add = fadd double %v, 3.0
  %mul = fmul double %add, %z
  store double %mul, ptr %out
  ret void
}

;--- operation.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %v = load double, ptr %x
  %add = fadd double %v, %y
  %mul = fmul double %add, %add
  store double %mul, ptr %out
  ret void
}

;--- element.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %p = getelementptr inbounds double, ptr %x, i64 1
  %v = load double, ptr %p
  %add = fadd double %v, %y
  %mul = fmul double %add, %z
  store double %mul, ptr %out
  ret void
}

;--- array.ll
define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %v = load double, ptr %out
  %add = fadd double %v, %y
  %mul = fmul double %add, %z
  store double %mul, ptr %out
  ret void
}
