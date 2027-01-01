// RUN: %eopt --print-activity-analysis='dataflow=false annotate=true' %s | FileCheck %s

// A memory transfer only carries a derivative when both its source and its
// destination are active.

// CHECK-LABEL: func.func @memcpy_const_src
// CHECK:         "llvm.intr.memcpy"({{.*}}) <{{.*}}> {enzyme.ici = true}
func.func @memcpy_const_src(%p: !llvm.ptr, %c: !llvm.ptr {enzyme.const}) {
  %len = llvm.mlir.constant(8) : i64
  "llvm.intr.memcpy"(%p, %c, %len) {isVolatile = false} : (!llvm.ptr, !llvm.ptr, i64) -> ()
  return
}

// CHECK-LABEL: func.func @memmove_const_src
// CHECK:         "llvm.intr.memmove"({{.*}}) <{{.*}}> {enzyme.ici = true}
func.func @memmove_const_src(%p: !llvm.ptr, %c: !llvm.ptr {enzyme.const}) {
  %len = llvm.mlir.constant(8) : i64
  "llvm.intr.memmove"(%p, %c, %len) {isVolatile = false} : (!llvm.ptr, !llvm.ptr, i64) -> ()
  return
}

// CHECK-LABEL: func.func @memcpy_inline_const_src
// CHECK:         "llvm.intr.memcpy.inline"({{.*}}) <{{.*}}> {enzyme.ici = true}
func.func @memcpy_inline_const_src(%p: !llvm.ptr, %c: !llvm.ptr {enzyme.const}) {
  %len = llvm.mlir.constant(8) : i64
  "llvm.intr.memcpy.inline"(%p, %c, %len) {isVolatile = false} : (!llvm.ptr, !llvm.ptr, i64) -> ()
  return
}

// CHECK-LABEL: func.func @memcpy_inline_const_dst
// CHECK:         "llvm.intr.memcpy.inline"({{.*}}) <{{.*}}> {enzyme.ici = true}
func.func @memcpy_inline_const_dst(%p: !llvm.ptr {enzyme.const}, %q: !llvm.ptr) {
  %len = llvm.mlir.constant(8) : i64
  "llvm.intr.memcpy.inline"(%p, %q, %len) {isVolatile = false} : (!llvm.ptr, !llvm.ptr, i64) -> ()
  return
}

// CHECK-LABEL: func.func @memcpy_active
// CHECK:         "llvm.intr.memcpy"({{.*}}) <{{.*}}> {enzyme.ici = false}
func.func @memcpy_active(%p: !llvm.ptr, %q: !llvm.ptr) {
  %len = llvm.mlir.constant(8) : i64
  "llvm.intr.memcpy"(%p, %q, %len) {isVolatile = false} : (!llvm.ptr, !llvm.ptr, i64) -> ()
  return
}

// CHECK-LABEL: func.func @memcpy_inline_active
// CHECK:         "llvm.intr.memcpy.inline"({{.*}}) <{{.*}}> {enzyme.ici = false}
func.func @memcpy_inline_active(%p: !llvm.ptr, %q: !llvm.ptr) {
  %len = llvm.mlir.constant(8) : i64
  "llvm.intr.memcpy.inline"(%p, %q, %len) {isVolatile = false} : (!llvm.ptr, !llvm.ptr, i64) -> ()
  return
}
