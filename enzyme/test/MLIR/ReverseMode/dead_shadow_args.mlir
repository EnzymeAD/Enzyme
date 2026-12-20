// RUN: %eopt %s --enzyme-wrap="infn=put outfn=rev argTys=enzyme_active,enzyme_dupnoneed mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=DEAD
// RUN: %eopt %s --enzyme-wrap="infn=put outfn=rev argTys=enzyme_active,enzyme_dup mode=ReverseModeCombined dead-shadow-args=1" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=LIVE
// RUN: %eopt %s --enzyme-wrap="infn=put outfn=rev argTys=enzyme_active,enzyme_dupnoneed mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=DEFAULT
// RUN: %eopt %s --enzyme-wrap="infn=twice outfn=rev argTys=enzyme_active,enzyme_active,enzyme_dupnoneed mode=ReverseModeCombined dead-shadow-args=2" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=TWICE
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
