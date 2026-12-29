// RUN: %eopt %s --enzyme-wrap="infn=put outfn=rev argTys=enzyme_active,enzyme_dupnoneed mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=DEAD
// RUN: %eopt %s --enzyme-wrap="infn=put outfn=rev argTys=enzyme_active,enzyme_dup mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=LIVE
// RUN: %eopt %s --enzyme-wrap="infn=put outfn=rev argTys=enzyme_active,enzyme_dupnoneed mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=DEFAULT
// RUN: %eopt %s --enzyme-wrap="infn=twice outfn=rev argTys=enzyme_active,enzyme_active,enzyme_dupnoneed mode=ReverseModeCombined dead-shadow-args=2" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=TWICE
// RUN: %eopt %s --enzyme-wrap="infn=guarded outfn=rev argTys=enzyme_active,enzyme_dupnoneed,enzyme_const mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GUARDED
// RUN: %eopt %s --enzyme-wrap="infn=repeat outfn=rev argTys=enzyme_active,enzyme_dupnoneed,enzyme_const mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=REPEAT
// RUN: %eopt %s --enzyme-wrap="infn=nested outfn=rev argTys=enzyme_active,enzyme_dupnoneed,enzyme_const mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=REPEAT
// RUN: not %eopt %s --enzyme-wrap="infn=put argTys=enzyme_active,enzyme_dup mode=ReverseModeCombined dead-shadow-args=0" 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: not %eopt %s --enzyme-wrap="infn=put argTys=enzyme_dup,enzyme_dup mode=ForwardMode dead-shadow-args=1" 2>&1 | FileCheck %s --check-prefix=FORWARD
// RUN: not %eopt %s --enzyme-wrap="infn=put argTys=enzyme_active,enzyme_dup mode=ReverseModeCombined dead-shadow-args=-1" 2>&1 | FileCheck %s --check-prefix=NEGATIVE
// INVALID: expected a duplicated argument at index 0
// NEGATIVE: expected a duplicated argument at index -1
// FORWARD: dead-shadow-args requires combined reverse mode

// The incoming seed stays live. Primal liveness is independent.
func.func @put(%x: f32, %out: memref<f32>) {
  memref.store %x, %out[] : memref<f32>
  return
}
// DEAD-LABEL: func.func private @rev(
// DEAD-NOT: memref.store
// DEAD: %[[G:.*]] = memref.load %arg2[]
// DEAD-NOT: memref.store
// DEAD: return %[[G]] : f32
// LIVE-LABEL: func.func private @rev(
// LIVE: memref.store %arg0, %arg1[]
// LIVE: %[[G:.*]] = memref.load %arg2[]
// LIVE-NOT: memref.store
// LIVE: return %[[G]] : f32
// DEFAULT-LABEL: func.func private @rev(
// DEFAULT: memref.load %arg2[]
// DEFAULT: memref.store {{.*}}, %arg2[]

// The first assignment must receive zero even when the outgoing shadow is dead.
func.func @twice(%x: f32, %y: f32, %out: memref<f32>) {
  memref.store %x, %out[] : memref<f32>
  memref.store %y, %out[] : memref<f32>
  return
}
// TWICE-LABEL: func.func private @rev(
// TWICE: memref.load %arg3[]
// TWICE: memref.store {{.*}}, %arg3[]
// TWICE: memref.load %arg3[]

// Skipping padding does not introduce another observation of the seed.
func.func @guarded(%x: f32, %out: memref<f32>, %skip: i1) {
  cf.cond_br %skip, ^done, ^write
^write:
  memref.store %x, %out[] : memref<f32>
  cf.br ^done
^done:
  return
}
// GUARDED-LABEL: func.func private @rev(
// GUARDED-NOT: memref.store
// GUARDED: memref.load
// GUARDED-NOT: memref.store
// GUARDED: return

// A single syntactic store may execute twice through an indirect backedge.
func.func @repeat(%x: f32, %out: memref<f32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  cf.br ^write(%c0 : index)
^write(%i: index):
  memref.store %x, %out[] : memref<f32>
  cf.br ^latch
^latch:
  %next = arith.addi %i, %c1 : index
  %more = arith.cmpi ult, %next, %n : index
  cf.cond_br %more, ^write(%next : index), ^done
^done:
  return
}
// REPEAT-LABEL: func.func private @rev(
// REPEAT: memref.load %[[PTR:.*]][]
// REPEAT: memref.store {{.*}}, %[[PTR]][]

// A nested block can execute repeatedly without a CFG backedge of its own.
func.func @nested(%x: f32, %out: memref<f32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    memref.store %x, %out[] : memref<f32>
  }
  return
}
