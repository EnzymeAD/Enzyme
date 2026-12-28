; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; A Julia MemoryRef holds a pointer to data next to the memory which owns them.
; Reading the data preserves the memory and goes through the pointer. The
; derivative does the same with the pointer of the shadow, so it has to preserve
; the memory of the shadow as well, which nothing else uses.

declare token @llvm.julia.gc_preserve_begin(...) #0

declare void @llvm.julia.gc_preserve_end(token) #0

declare void @inactive(ptr) #0

declare ptr @julia.pointer_from_objref(ptr addrspace(10)) #1

declare noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr) #2

define double @read(ptr %ref) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  %val = load double, ptr %ptr, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %val
}

; Nothing which this preserve covers is differentiated.
define double @show(ptr %ref, double %x) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  call void @inactive(ptr %ptr)
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %x
}

; The derivative of a store of a constant still goes through the pointer of the
; shadow.
define void @zero(ptr %ref) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  store double 0.000000e+00, ptr %ptr, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret void
}

; So does the shadow of a pointer which is loaded through it.
define double @next(ptr %ref) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  %elt = load ptr, ptr %ptr, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  %val = load double, ptr %elt, align 8
  ret double %val
}

; Only the argument whose pointer is accessed needs its shadow preserved.
define double @two_args(ptr addrspace(10) noalias %a, ptr addrspace(10) noalias %b) {
entry:
  %pa = call ptr @julia.pointer_from_objref(ptr addrspace(10) %a)
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %b)
  %val = load double, ptr %pa, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %val
}

; Pure arithmetic and stack-alloca accesses do not need the preserved shadow.
define double @arith_and_stack(ptr %ref, double %x) {
entry:
  %tmp = alloca double, align 8
  store double %x, ptr %tmp, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  %y = load double, ptr %tmp, align 8
  %z = fmul double %y, %x
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %z
}

; Multi-block preserves also decide per argument.
define double @multiblock(ptr addrspace(10) noalias %a, ptr addrspace(10) noalias %b, i1 %cond) {
entry:
  %pa = call ptr @julia.pointer_from_objref(ptr addrspace(10) %a)
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %b)
  br i1 %cond, label %then, label %else
then:
  %v1 = load double, ptr %pa, align 8
  br label %merge
else:
  br label %merge
merge:
  %res = phi double [ %v1, %then ], [ 0.000000e+00, %else ]
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %res
}

; Preserving a box that holds a child object must preserve the box's shadow when
; the child is accessed through a raw pointer.
define double @box_child(double %x, ptr %out_box) {
entry:
  %obj = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr null)
  store double %x, ptr addrspace(10) %obj, align 8
  %box = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr null)
  store ptr addrspace(10) %obj, ptr addrspace(10) %box, align 8
  store ptr addrspace(10) %box, ptr %out_box, align 8
  %p = call ptr @julia.pointer_from_objref(ptr addrspace(10) %obj)
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %box)
  %val = load double, ptr %p, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %val
}

declare double @__enzyme_fwddiff(...)

define double @dread(ptr %ref, ptr %dref) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @read, ptr %ref, ptr %dref)
  ret double %r
}

define double @dshow(ptr %ref, ptr %dref, double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @show, ptr %ref, ptr %dref, double %x, double %dx)
  ret double %r
}

define void @dzero(ptr %ref, ptr %dref) {
entry:
  call double (...) @__enzyme_fwddiff(ptr @zero, ptr %ref, ptr %dref)
  ret void
}

define double @dnext(ptr %ref, ptr %dref) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @next, ptr %ref, ptr %dref)
  ret double %r
}

define double @dtwo_args(ptr addrspace(10) %a, ptr addrspace(10) %da, ptr addrspace(10) %b, ptr addrspace(10) %db) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @two_args, ptr addrspace(10) %a, ptr addrspace(10) %da, ptr addrspace(10) %b, ptr addrspace(10) %db)
  ret double %r
}

define double @darith_and_stack(ptr %ref, ptr %dref, double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @arith_and_stack, ptr %ref, ptr %dref, double %x, double %dx)
  ret double %r
}

define double @dmultiblock(ptr addrspace(10) %a, ptr addrspace(10) %da, ptr addrspace(10) %b, ptr addrspace(10) %db, i1 %c) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @multiblock, ptr addrspace(10) %a, ptr addrspace(10) %da, ptr addrspace(10) %b, ptr addrspace(10) %db, i1 %c)
  ret double %r
}

define double @dbox_child(double %x, double %dx, ptr %ob, ptr %dob) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @box_child, double %x, double %dx, ptr %ob, ptr %dob)
  ret double %r
}

attributes #0 = { nofree "enzyme_inactive" }
attributes #1 = { nounwind readnone }
attributes #2 = { nounwind }

; CHECK: define internal double @fwddifferead(ptr {{.*}}%ref, ptr {{.*}}%"ref'")
; CHECK: %"ptr'ipl" = load ptr, ptr %"ref'"
; CHECK: %"slot'ipg" = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %"ref'", i64 0, i32 1
; CHECK: %"mem'ipl" = load ptr addrspace(10), ptr %"slot'ipg"
; CHECK-NEXT: %mem = load ptr addrspace(10), ptr %slot
; CHECK-NEXT: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'ipl")
; CHECK-NEXT: %"val'ipl" = load double, ptr %"ptr'ipl"
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])
; CHECK-NEXT: ret double %"val'ipl"

; CHECK: define internal double @fwddiffeshow(ptr {{.*}}%ref, ptr {{.*}}%"ref'", double %x, double %"x'")
; CHECK: %mem = load ptr addrspace(10), ptr %slot
; CHECK-NEXT: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
; CHECK-NEXT: call void @inactive(ptr %ptr)
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])
; CHECK-NEXT: ret double %"x'"

; CHECK: define internal void @fwddiffezero(ptr {{.*}}%ref, ptr {{.*}}%"ref'")
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'ipl")
; CHECK-NEXT: store double 0.000000e+00, ptr %"ptr'ipl"
; CHECK-NEXT: store double 0.000000e+00, ptr %ptr
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal double @fwddiffenext(ptr {{.*}}%ref, ptr {{.*}}%"ref'")
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'ipl")
; CHECK-NEXT: %"elt'ipl" = load ptr, ptr %"ptr'ipl"
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal double @fwddiffetwo_args(ptr addrspace(10) noalias %a, ptr addrspace(10) %"a'", ptr addrspace(10) noalias %b, ptr addrspace(10) %"b'")
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %"a'", ptr addrspace(10) %b)
; CHECK-NEXT: %"val'ipl" = load double, ptr
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal double @fwddiffearith_and_stack(ptr {{.*}}%ref, ptr {{.*}}%"ref'", double %x, double %"x'")
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
; CHECK: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal double @fwddiffemultiblock(ptr addrspace(10) noalias %a, ptr addrspace(10) %"a'", ptr addrspace(10) noalias %b, ptr addrspace(10) %"b'", i1 %cond)
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %"a'", ptr addrspace(10) %b)

; CHECK: define internal double @fwddiffebox_child(double %x, double %"x'", ptr {{.*}}%out_box, ptr {{.*}}%"out_box'")
; CHECK: %box = call noalias ptr addrspace(10) @julia.gc_alloc_obj
; CHECK-NEXT: [[DBOX:%.+]] = call noalias ptr addrspace(10) @julia.gc_alloc_obj
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %box, ptr addrspace(10) [[DBOX]])
; CHECK-NEXT: %"val'ipl" = load double, ptr
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])
