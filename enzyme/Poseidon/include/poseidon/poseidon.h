//===- poseidon.h - public header for applications ------------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// poseidon_metric, and how a program marks the code Poseidon optimizes, which
// takes no header. A site is code whose floating-point operations Poseidon
// profiles and rewrites: a function with the attribute poseidon_optimize, or
// one call made through __poseidon_optimize. A site without an accuracy target
// of its own is solved under the compile's -poseidon-tau or
// -poseidon-cost-budget.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_POSEIDON_H
#define POSEIDON_POSEIDON_H

// No warnings of a program's own compile flags in here.
#pragma GCC system_header

/// __poseidon_optimize makes one call of a function a site. The program
/// declares it, as it declares __enzyme_autodiff, and nothing defines it:
///
///   extern int poseidon_tau;
///   template <typename R, typename... T>
///   R __poseidon_optimize(void *, T...);        // C++
///   double __poseidon_optimize(void *, ...);    // C
///
///   __poseidon_optimize<double>((void *)fn, args...)
///   __poseidon_optimize<double>((void *)fn, poseidon_tau, t, args...)
///
/// Either is replaced by the call fn(args...), whose arguments have the types
/// of fn's parameters; the second gives the site the relative accuracy target
/// t, a constant. The profiler makes the shadows of the pointers passed. A
/// program that has its own passes them as to __enzyme_autodiff, with a marker
/// before each pointer:
///
///   enzyme_const x      x, constant to the derivative
///   enzyme_out x        a floating-point x whose derivative is taken
///   enzyme_dup p dp     a pointer p and the shadow dp that holds its adjoint
///   poseidon_shadow p   a pointer p whose shadow the profiler makes
///
/// Enzyme's other argument markers (enzyme_primal_return, ...) are read as
/// Enzyme reads them, and poseidon_tau may stand before any argument or last.
/// __poseidon_fp_optimize and __enzyme_fp_optimize are older names of
/// __poseidon_optimize.

// poseidon_metric keeps its plain name in C and C++ alike and never throws.
#ifdef __cplusplus
#define POSEIDON_SITE_HELPER inline __attribute__((nothrow))
#else
#define POSEIDON_SITE_HELPER static inline __attribute__((nothrow))
#endif

/// Where a profiling run writes its profile and -poseidon-profile-use reads it
/// when neither is told otherwise; POSEIDON_PROFILE_DIR overrides it for the
/// run.
#define POSEIDON_DEFAULT_PROFILE_DIR "./poseidon.profile"

#ifdef __cplusplus
extern "C" {
#endif

/// The profiler's, which only a program compiled to generate a profile has.
__attribute__((weak, nothrow)) void __poseidon_metric(const char *name,
                                                      double value);

/// Declares the quantity of interest of a profiling run, the program's result,
/// as `name` = `value`; the last call counts. poseidon-kappa measures each
/// site's condition number against it. In any other build it does nothing.
POSEIDON_SITE_HELPER void poseidon_metric(const char *name, double value) {
  if (__poseidon_metric)
    __poseidon_metric(name, value);
}

#ifdef __cplusplus
}
#endif

#undef POSEIDON_SITE_HELPER

#endif // POSEIDON_POSEIDON_H
