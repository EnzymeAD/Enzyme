// RUN: %eopt %s --enzyme-wrap="infn=rmw outfn= argTys=enzyme_dup,enzyme_dup,enzyme_const retTys=enzyme_dup mode=ForwardMode" --canonicalize | FileCheck %s --check-prefix=FWD
// RUN: %eopt %s --enzyme-wrap="infn=rmw outfn= argTys=enzyme_active,enzyme_dup,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=REV

// The derivative of an atomic add keeps the primal's denormal flag.

#map = affine_map<(d0) -> (d0)>
func.func @rmw(%v: f32, %m: memref<?xf32>, %i: index) -> f32 {
  %r = enzyme.affine_atomic_rmw addf %v, %m, (#map) [%i] monotonic ignore_denormal_mode : (f32, memref<?xf32>) -> f32
  return %r : f32
}

// FWD-LABEL: func.func @rmw
// FWD:         enzyme.affine_atomic_rmw addf %{{.+}}, %{{.+}}, (#{{.+}}) [%{{.+}}] monotonic ignore_denormal_mode :
// FWD:         enzyme.affine_atomic_rmw addf %{{.+}}, %{{.+}}, (#{{.+}}) [%{{.+}}] monotonic ignore_denormal_mode :

// REV-LABEL: func.func @rmw
// REV:         enzyme.affine_atomic_rmw addf %{{.+}}, %{{.+}}, (#{{.+}}) [%{{.+}}] monotonic ignore_denormal_mode :
// REV:         enzyme.affine_atomic_rmw addf %{{.+}}, %{{.+}}, (#{{.+}}) [%{{.+}}] monotonic ignore_denormal_mode fastmath<fast> :
