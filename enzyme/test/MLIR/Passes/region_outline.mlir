// RUN: %eopt --outline-enzyme-regions --split-input-file --verify-diagnostics %s | FileCheck %s

func.func @to_outline(%26: !llvm.ptr, %27: !llvm.ptr, %28: !llvm.ptr, %29: !llvm.ptr) {
  %cst = arith.constant 5.6 : f64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.parallel (%arg2, %arg3, %arg4) = (%c0, %c0, %c0) to (%c1, %c1, %c1) step (%c1, %c1, %c1) {
    scf.parallel (%arg5, %arg6, %arg7) = (%c0, %c0, %c0) to (%c4, %c1, %c1) step (%c1, %c1, %c1) {
      memref.alloca_scope  {
        scf.execute_region {
          enzyme.autodiff_region(%26, %27, %28, %29) {
          ^bb0(%arg8: !llvm.ptr, %arg9: !llvm.ptr):
            %63 = arith.index_castui %arg5 : index to i64
            %64 = llvm.getelementptr inbounds|nuw %arg8[%63] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            %65 = llvm.load %64 invariant <alignment = 4> : !llvm.ptr -> f32
            %66 = arith.extf %65 : f32 to f64
            %67 = arith.mulf %66, %cst fastmath<contract> : f64
            %68 = arith.truncf %67 : f64 to f32
            %69 = llvm.getelementptr inbounds|nuw %arg9[%63] : (!llvm.ptr, i64) -> !llvm.ptr, f32
            llvm.store %68, %69 <alignment = 4> : f32, !llvm.ptr
            enzyme.yield
          } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], fn = "outlined_func", ret_activity = []}> : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          scf.yield
        }
      }
      scf.reduce 
    }
    scf.reduce 
  }
  return
}

// CHECK-LABEL:   func.func private @to_outline_to_diff0(
// CHECK-SAME:      %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: !llvm.ptr,
// CHECK-SAME:      %[[ARG2:.*]]: index) {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 5.600000e+00 : f64
// CHECK:           %[[INDEX_CASTUI_0:.*]] = arith.index_castui %[[ARG2]] : index to i64
// CHECK:           %[[GETELEMENTPTR_0:.*]] = llvm.getelementptr inbounds|nuw %[[ARG0]]{{\[}}%[[INDEX_CASTUI_0]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:           %[[LOAD_0:.*]] = llvm.load %[[GETELEMENTPTR_0]] invariant <alignment = 4> : !llvm.ptr -> f32
// CHECK:           %[[EXTF_0:.*]] = arith.extf %[[LOAD_0]] : f32 to f64
// CHECK:           %[[MULF_0:.*]] = arith.mulf %[[EXTF_0]], %[[CONSTANT_0]] fastmath<contract> : f64
// CHECK:           %[[TRUNCF_0:.*]] = arith.truncf %[[MULF_0]] : f64 to f32
// CHECK:           %[[GETELEMENTPTR_1:.*]] = llvm.getelementptr inbounds|nuw %[[ARG1]]{{\[}}%[[INDEX_CASTUI_0]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:           llvm.store %[[TRUNCF_0]], %[[GETELEMENTPTR_1]] <alignment = 4> : f32, !llvm.ptr
// CHECK:           return
// CHECK:         }

// -----

llvm.func internal @d_Z6squarePfS_(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr, %arg3: !llvm.ptr) {
  %0 = llvm.mlir.constant(5.600000e+00 : f64) : f64
  enzyme.autodiff_region(%arg0, %arg1, %arg2, %arg3) {
  ^bb0(%arg4: !llvm.ptr, %arg5: !llvm.ptr):
    %1 = nvvm.read.ptx.sreg.tid.x : i32
    %2 = llvm.zext nneg %1 : i32 to i64
    %3 = llvm.getelementptr inbounds|nuw %arg4[%2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %4 = llvm.load %3 <alignment = 4> : !llvm.ptr -> f32
    %5 = llvm.fpext %4 : f32 to f64
    %6 = llvm.fmul %5, %0 fastmath<contract> : f64
    %7 = llvm.fptrunc %6 : f64 to f32
    %8 = llvm.getelementptr inbounds|nuw %arg5[%2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %7, %8 <alignment = 4> : f32, !llvm.ptr
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], fn = "_Z6squarePfS_", ret_activity = []}> attributes {fn_attrs = {CConv = #llvm.cconv<ccc>, arg_attrs = [{llvm.noalias, llvm.nocapture, llvm.noundef, llvm.readonly}, {llvm.noalias, llvm.nocapture, llvm.noundef, llvm.writeonly}], dso_local, frame_pointer = #llvm.framePointerKind<all>, linkage = #llvm.linkage<internal>, memory_effects = #llvm.memory_effects<other = none, argMem = readwrite, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, passthrough = ["mustprogress", "nofree", "norecurse", "nosync", ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_86"]], sym_visibility = "private", target_cpu = "sm_86", target_features = #llvm.target_features<["+ptx88", "+sm_86"]>, unnamed_addr = 0 : i64, visibility_ = 0 : i64, will_return}} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
  llvm.return
}

// Attributes should be passed back to the outlined function
// CHECK: func.func private @d_Z6squarePfS__to_diff0(%arg0: !llvm.ptr {llvm.noalias, llvm.nocapture, llvm.noundef, llvm.readonly}, %arg1: !llvm.ptr {llvm.noalias, llvm.nocapture, llvm.noundef, llvm.writeonly}) attributes {CConv = #llvm.cconv<ccc>, dso_local, frame_pointer = #llvm.framePointerKind<all>, linkage = #llvm.linkage<internal>, memory_effects = #llvm.memory_effects<other = none, argMem = readwrite, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, passthrough = ["mustprogress", "nofree", "norecurse", "nosync", ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_86"]], target_cpu = "sm_86", target_features = #llvm.target_features<["+ptx88", "+sm_86"]>, unnamed_addr = 0 : i64, visibility_ = 0 : i64, will_return} {

// -----

func.func @outline_multi(%x: f64, %dr: f64) -> (f64, f64) {
  %r0 = enzyme.autodiff_region(%x, %dr) {
  ^bb0(%arg0: f64):
    %sq = arith.mulf %arg0, %arg0 : f64
    enzyme.yield %sq : f64
  } <{activity=[#enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64

  %r1 = enzyme.autodiff_region(%x, %dr) {
  ^bb0(%arg0: f64):
    %add = arith.addf %arg0, %arg0 : f64
    enzyme.yield %add : f64
  } <{activity=[#enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %r0, %r1 : f64, f64
}

// CHECK: func.func @outline_multi(%arg0: f64, %arg1: f64) -> (f64, f64) {
// CHECK-NEXT:    %0 = enzyme.autodiff @outline_multi_to_diff0(%arg0, %arg1) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]> : (f64, f64) -> f64
// CHECK-NEXT:    %1 = enzyme.autodiff @outline_multi_to_diff1(%arg0, %arg1) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]> : (f64, f64) -> f64
// CHECK-NEXT:    return %0, %1 : f64, f64
// CHECK-NEXT:  }

// CHECK: func.func private @outline_multi_to_diff1(%arg0: f64) -> f64 {
// CHECK-NEXT:    %0 = arith.addf %arg0, %arg0 : f64
// CHECK-NEXT:    return %0 : f64
// CHECK-NEXT:  }

// CHECK: func.func private @outline_multi_to_diff0(%arg0: f64) -> f64 {
// CHECK-NEXT:    %0 = arith.mulf %arg0, %arg0 : f64
// CHECK-NEXT:    return %0 : f64
// CHECK-NEXT:  }

// -----

func.func @free_var_ordering(%x: f64) -> f64 {
  %const = arith.constant 2.0 : f64
  %seed = arith.constant 1.0 : f64

  %grad = enzyme.autodiff_region(%x, %seed) {
  ^bb0(%arg0: f64):
    %mul = arith.mulf %arg0, %const : f64
    enzyme.yield %mul : f64
  } <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (f64, f64) -> f64

  return %grad : f64
}

// CHECK: func.func @free_var_ordering(%arg0: f64) -> f64 {
// CHECK-NEXT:    %[[CONST:.*]] = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:    %[[SEED:.*]] = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:    %[[GRAD:.*]] = enzyme.autodiff @free_var_ordering_to_diff0(%arg0, %[[SEED]]) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]> : (f64, f64) -> f64
// CHECK-NEXT:    return %[[GRAD]] : f64
// CHECK-NEXT:  }

// CHECK: func.func private @free_var_ordering_to_diff0(%arg0: f64) -> f64 {
// CHECK-NEXT:    %[[CONST:.*]] = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:    %[[MUL:.*]] = arith.mulf %arg0, %[[CONST]] : f64
// CHECK-NEXT:    return %[[MUL]] : f64
// CHECK-NEXT:  }

// -----

func.func @free_var_with_dup(%x: memref<f64>, %dx: memref<f64>) {
  %const = arith.constant 2.0 : f64
  %seed = arith.constant 1.0 : f64

  enzyme.autodiff_region(%x, %dx, %seed) {
  ^bb0(%arg0: memref<f64>):
    %val = memref.load %arg0[] : memref<f64>
    %mul = arith.mulf %val, %const : f64
    enzyme.yield %mul : f64
  } <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>]
  }> : (memref<f64>, memref<f64>, f64) -> ()

  return
}

// CHECK: func.func @free_var_with_dup(%arg0: memref<f64>, %arg1: memref<f64>) {
// CHECK-NEXT:    %[[CST:.*]] = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:    %[[SEED:.*]] = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:    enzyme.autodiff @free_var_with_dup_to_diff0(%arg0, %arg1, %[[SEED]]) <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]> : (memref<f64>, memref<f64>, f64) -> ()
// CHECK-NEXT:    return
// CHECK-NEXT:  }

// CHECK:  func.func private @free_var_with_dup_to_diff0(%arg0: memref<f64>) -> f64 {
// CHECK-NEXT:    %[[CST:.*]] = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:    %[[LOAD:.*]] = memref.load %arg0[] : memref<f64>
// CHECK-NEXT:    %[[MUL:.*]] = arith.mulf %[[LOAD]], %[[CST]] : f64
// CHECK-NEXT:    return %[[MUL]] : f64
// CHECK-NEXT:  }

// -----

func.func @dsquare(%arg0: f64, %arg1: f64) -> f64 {
  %0 = enzyme.autodiff_region(%arg0, %arg1) {
  ^bb0(%arg2: f64):
    %1 = arith.mulf %arg0, %arg2 : f64
    enzyme.yield %1 : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %0 : f64
}

// CHECK-LABEL: func.func @dsquare(
// CHECK-SAME: %[[X:.*]]: f64, %[[SEED:.*]]: f64) -> f64
// CHECK-NEXT: %[[D:.*]] = enzyme.autodiff @dsquare_to_diff0(%[[X]], %[[X]], %[[SEED]])
// CHECK-SAME: <activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]> : (f64, f64, f64) -> f64
// CHECK-NEXT: return %[[D]] : f64
// CHECK-LABEL: func.func private @dsquare_to_diff0(
// CHECK-SAME: %[[PRIMAL:.*]]: f64, %[[CAPTURE:.*]]: f64) -> f64
// CHECK-NEXT: %[[PRODUCT:.*]] = arith.mulf %[[CAPTURE]], %[[PRIMAL]] : f64
// CHECK-NEXT: return %[[PRODUCT]] : f64

// -----

func.func @dsquare_fwd(%arg0: f64, %arg1: f64) -> f64 {
  %0 = enzyme.fwddiff_region(%arg0, %arg1) {
  ^bb0(%arg2: f64):
    %1 = arith.mulf %arg0, %arg2 : f64
    enzyme.yield %1 : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %0 : f64
}

// CHECK-LABEL: func.func @dsquare_fwd(
// CHECK-SAME: %[[X:.*]]: f64, %[[SEED:.*]]: f64) -> f64
// CHECK-NEXT: %[[D:.*]] = enzyme.fwddiff @dsquare_fwd_to_fwddiff0(%[[X]], %[[SEED]], %[[X]])
// CHECK-SAME: <activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]> : (f64, f64, f64) -> f64
// CHECK-NEXT: return %[[D]] : f64
// CHECK-LABEL: func.func private @dsquare_fwd_to_fwddiff0(
// CHECK-SAME: %[[PRIMAL:.*]]: f64, %[[CAPTURE:.*]]: f64) -> f64
// CHECK-NEXT: %[[PRODUCT:.*]] = arith.mulf %[[CAPTURE]], %[[PRIMAL]] : f64
// CHECK-NEXT: return %[[PRODUCT]] : f64

// -----

// The derivative of a read depends on whether the capture aliases the primal.
func.func @active_read(%x: memref<f64>, %dx: memref<f64>, %v: memref<f64>) -> f64 {
  // expected-error@+1 {{ambiguous alias between AD region buffers}}
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: memref<f64>):
    %r = memref.load %v[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, memref<f64>) -> f64
  return %d : f64
}

// -----

func.func @two_captures(%x: f64, %dx: f64, %v: memref<f64>, %w: memref<f64>) -> f64 {
  // expected-error@+1 {{ambiguous alias between AD region buffers}}
  %d = enzyme.autodiff_region(%x, %dx) {
  ^bb0(%p: f64):
    memref.store %p, %v[] : memref<f64>
    %r = memref.load %w[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %d : f64
}

// -----

// The write through the block argument also affects the capture.
func.func @constant_primal(%v: memref<f64>, %x: f64, %dx: f64) -> f64 {
  // expected-error@+1 {{cannot write to a capture aliasing a constant primal}}
  %d = enzyme.fwddiff_region(%v, %x, %dx) {
  ^bb0(%buf: memref<f64>, %p: f64):
    memref.store %p, %buf[] : memref<f64>
    %r = memref.load %v[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, f64, f64) -> f64
  return %d : f64
}

// -----

func.func @conflict(%x: memref<f64>, %dx: memref<f64>, %dy: memref<f64>) -> f64 {
  // expected-error@+1 {{conflicting shadows for aliased primal buffers}}
  %d = enzyme.fwddiff_region(%x, %dx, %x, %dy) {
  ^bb0(%p: memref<f64>, %q: memref<f64>):
    %r = memref.load %x[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, memref<f64>, memref<f64>, memref<f64>) -> f64
  return %d : f64
}

// -----

func.func @escape(%v: memref<f64>, %x: f64, %dx: f64) -> memref<f64> {
  // expected-error@+1 {{temporary shadow of captured buffer would escape}}
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    memref.store %p, %v[] : memref<f64>
    enzyme.yield %v : memref<f64>
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> memref<f64>
  return %d : memref<f64>
}

// -----

func.func private @unknown(memref<f64>)
func.func @call(%v: memref<f64>) {
  enzyme.fwddiff_region() {
    // expected-error@+1 {{cannot determine effects on AD region buffer}}
    func.call @unknown(%v) : (memref<f64>) -> ()
    enzyme.yield
  } <{activity = [], ret_activity = []}> : () -> ()
  return
}

// -----

func.func @free(%v: memref<f64>) {
  enzyme.fwddiff_region() {
    // expected-error@+1 {{expected only reads and writes to AD region buffer}}
    memref.dealloc %v : memref<f64>
    enzyme.yield
  } <{activity = [], ret_activity = []}> : () -> ()
  return
}

// -----

// Equal types and the same base allocation do not imply equal views.
func.func @shifted(%v: memref<3xf64>, %x: f64, %dx: f64, %i: index, %j: index) -> f64 {
  %a = memref.subview %v[%i] [2] [1] : memref<3xf64> to memref<2xf64, strided<[1], offset: ?>>
  %b = memref.subview %v[%j] [2] [1] : memref<3xf64> to memref<2xf64, strided<[1], offset: ?>>
  // expected-error@+1 {{ambiguous alias between AD region buffers}}
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    %zero = arith.constant 0 : index
    memref.store %p, %a[%zero] : memref<2xf64, strided<[1], offset: ?>>
    %r = memref.load %b[%zero] : memref<2xf64, strided<[1], offset: ?>>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %d : f64
}

// -----

// An opaque pointer provides no extent for allocating a temporary shadow.
func.func @unknown_size(%v: !llvm.ptr, %x: f64, %dx: f64) {
  // expected-error@+1 {{temporary shadow requires a ranked identity-layout memref and width one}}
  enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    llvm.store %p, %v : f64, !llvm.ptr
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = []}> : (f64, f64) -> ()
  return
}
