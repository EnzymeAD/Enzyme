; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-no-type-error-level=1 -enzyme-strict-aliasing=0 -enzyme -disable-output 2>&1 | FileCheck %s; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-no-type-error-level=1 -enzyme-strict-aliasing=0 -passes="enzyme" -disable-output 2>&1 | FileCheck %s
; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-no-type-error-level=1 -enzyme-strict-aliasing=0 -enzyme-unsupported-diag-fallback -enzyme -disable-output 2>&1 | FileCheck %s --check-prefix=FALLBACK; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-no-type-error-level=1 -enzyme-strict-aliasing=0 -enzyme-unsupported-diag-fallback -passes="enzyme" -disable-output 2>&1 | FileCheck %s --check-prefix=FALLBACK
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-no-type-error-level=1 -enzyme-strict-aliasing=0 -enzyme-runtime-error -enzyme -verify -S | FileCheck %s --check-prefix=RUNTIME; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-no-type-error-level=1 -enzyme-strict-aliasing=0 -enzyme-runtime-error -passes="enzyme,verify" -S | FileCheck %s --check-prefix=RUNTIME

; When invertPointerM cannot find a shadow for an active value (such as an
; integer min/max intrinsic stored into untyped memory at -O0, or an external
; global without a marked shadow), report a structured Enzyme diagnostic via
; EmitNoShadowError instead of dumping the module and aborting on an assertion.

@ext_ptr_global = external global ptr, section "custom"

declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.umax.i64(i64, i64)
declare void @__enzyme_autodiff(...)

define void @umin_store(ptr %p, i64 %b) !dbg !5 {
entry:
  %a = load i64, ptr %p, align 8, !dbg !8
  %m = call i64 @llvm.umin.i64(i64 %a, i64 %b), !dbg !9
  %dst = getelementptr i64, ptr %p, i64 1, !dbg !10
  store i64 %m, ptr %dst, align 8, !dbg !10
  ret void, !dbg !11
}

define void @caller_umin(ptr %p, ptr %dp, i64 %b) {
entry:
  call void (...) @__enzyme_autodiff(ptr @umin_store, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", i64 %b)
  ret void
}

define void @umax_store(ptr %p, i64 %b) {
entry:
  %a = load i64, ptr %p, align 8
  %m = call i64 @llvm.umax.i64(i64 %a, i64 %b)
  %dst = getelementptr i64, ptr %p, i64 1
  store i64 %m, ptr %dst, align 8
  ret void
}

define void @caller_umax(ptr %p, ptr %dp, i64 %b) {
entry:
  call void (...) @__enzyme_autodiff(ptr @umax_store, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", i64 %b)
  ret void
}

define void @umax_vec(ptr %p, i64 %b) {
entry:
  %a = load i64, ptr %p, align 8
  %m = call i64 @llvm.umax.i64(i64 %a, i64 %b)
  %dst = getelementptr i64, ptr %p, i64 1
  store i64 %m, ptr %dst, align 8
  ret void
}

define void @caller_umax_vec(ptr %p, ptr %dp1, ptr %dp2, i64 %b) {
entry:
  call void (...) @__enzyme_autodiff(ptr @umax_vec, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %p, ptr %dp1, ptr %dp2, metadata !"enzyme_const", i64 %b)
  ret void
}

define void @two_branches(ptr %p, i64 %b, i1 %cond) {
entry:
  %a = load i64, ptr %p, align 8
  %m = call i64 @llvm.umax.i64(i64 %a, i64 %b)
  br i1 %cond, label %then, label %else

then:
  %dst1 = getelementptr i64, ptr %p, i64 1
  store i64 %m, ptr %dst1, align 8
  ret void

else:
  %dst2 = getelementptr i64, ptr %p, i64 2
  store i64 %m, ptr %dst2, align 8
  ret void
}

define void @caller_two_branches(ptr %p, ptr %dp, i64 %b, i1 %cond) {
entry:
  call void (...) @__enzyme_autodiff(ptr @two_branches, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", i64 %b, metadata !"enzyme_const", i1 %cond)
  ret void
}

define void @use_ext_global(ptr %p) {
entry:
  %g = load ptr, ptr @ext_ptr_global, align 8
  %v = load double, ptr %g, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  ret void
}

define void @caller_ext_global(ptr %p, ptr %dp) {
entry:
  call void (...) @__enzyme_autodiff(ptr @use_ext_global, metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "test", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "zip.rs", directory: "/src")
!2 = !{}
!3 = !{i32 2, !"Dwarf Version", i32 4}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "umin_store", scope: !1, file: !1, line: 10, type: !6, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !2)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = !DILocation(line: 11, column: 3, scope: !5)
!9 = !DILocation(line: 12, column: 7, scope: !5)
!10 = !DILocation(line: 13, column: 3, scope: !5)
!11 = !DILocation(line: 14, column: 1, scope: !5)

; CHECK-NOT: ; ModuleID
; CHECK: error: {{.*}}zip.rs:12:7: in function preprocess_umin_store void (ptr, i64): Enzyme: cannot find shadow for {{.*}}@llvm.umin.i64
; CHECK-NOT: cannot find deal with ptr that isnt arg
; CHECK-NOT: Assertion

; FALLBACK: error: {{.*}}zip.rs:12:7: in function preprocess_umin_store void (ptr, i64): Enzyme: cannot find shadow for {{.*}}@llvm.umin.i64
; FALLBACK-NOT: cannot find deal with ptr that isnt arg
; FALLBACK-NOT: Assertion

; RUNTIME: @.str = private unnamed_addr constant {{.*}}c"cannot find shadow for {{.*}}@llvm.umin.i64{{.*}}in 'umin_store' at /src/zip.rs:12\0A\00"

; RUNTIME-LABEL: {{^}}define internal void @diffeumin_store(
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: store i64 0, ptr

; RUNTIME-LABEL: {{^}}define internal void @diffeumax_store(
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: store i64 0, ptr

; RUNTIME-LABEL: {{^}}define internal void @diffe2umax_vec(
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: store i64 0, ptr
; RUNTIME-NEXT: store i64 0, ptr

; RUNTIME-LABEL: {{^}}define internal void @diffetwo_branches(
; RUNTIME: then:
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: store i64 0, ptr
; RUNTIME: else:
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: store i64 0, ptr

; RUNTIME-LABEL: {{^}}define internal void @diffeuse_ext_global(
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
