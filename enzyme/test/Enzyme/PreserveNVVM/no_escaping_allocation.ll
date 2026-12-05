; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -preserve-nvvm -S | FileCheck %s --check-prefixes=CHECK,BEGIN; fi
; RUN: %opt < %s %newLoadEnzyme -passes="preserve-nvvm" -S | FileCheck %s --check-prefixes=CHECK,BEGIN
; RUN: %opt < %s %newLoadEnzyme -passes="preserve-nvvm,preserve-nvvm-end" -S | FileCheck %s --check-prefixes=CHECK,END

; A function registered through an __enzyme_no_escaping_allocation global,
; or annotated enzyme_no_escaping_allocation by the clang plugin, gets the
; enzyme_no_escaping_allocation attribute. A registration of a function this
; module defines is removed. One of a function this module only declares is
; kept until the end of the pipeline, as the attribute on the declaration is
; lost when the declaration is linked against the definition.

source_filename = "no_escaping_allocation.ll"

@.str.ann = private unnamed_addr constant [30 x i8] c"enzyme_no_escaping_allocation\00", section "llvm.metadata"
@.str.file = private unnamed_addr constant [26 x i8] c"no_escaping_allocation.ll\00", section "llvm.metadata"

@llvm.global.annotations = appending global [1 x { i8*, i8*, i8*, i32, i8* }] [
  { i8*, i8*, i8*, i32, i8* } { i8* bitcast (void (double*)* @annotated to i8*), i8* getelementptr inbounds ([30 x i8], [30 x i8]* @.str.ann, i32 0, i32 0), i8* getelementptr inbounds ([26 x i8], [26 x i8]* @.str.file, i32 0, i32 0), i32 1, i8* null }
], section "llvm.metadata"

declare void @registered(double*)

declare void @registered_array(double*)

declare void @annotated(double*)

declare void @unmarked(double*)

define void @defined(double* %x) {
entry:
  ret void
}

@__enzyme_no_escaping_allocation = global i8* bitcast (void (double*)* @registered to i8*)
@__enzyme_no_escaping_allocation_arr = global [1 x i8*] [i8* bitcast (void (double*)* @registered_array to i8*)]
@__enzyme_no_escaping_allocation_defined = global i8* bitcast (void (double*)* @defined to i8*)

define void @use(double* %x) {
entry:
  call void @registered(double* %x)
  call void @registered_array(double* %x)
  call void @annotated(double* %x)
  call void @unmarked(double* %x)
  call void @defined(double* %x)
  ret void
}

; BEGIN: @__enzyme_no_escaping_allocation = global {{.*}}@registered
; BEGIN-NEXT: @__enzyme_no_escaping_allocation_arr = global {{.*}}@registered_array
; CHECK-NOT: @__enzyme_no_escaping_allocation
; CHECK: declare void @registered(double*) #[[ATTR:[0-9]+]]
; CHECK: declare void @registered_array(double*) #[[ATTR]]
; CHECK: declare void @annotated(double*) #[[ATTR]]
; CHECK: declare void @unmarked(double*){{$}}
; CHECK: define void @defined(double* %x) #[[ATTR]]
; CHECK: attributes #[[ATTR]] = { {{.*}}"enzyme_no_escaping_allocation"
