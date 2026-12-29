! The !$enzyme sentinel in fixed form (-ffixed-form): c$enzyme, *$enzyme or !$enzyme from
! column 1. The sentinel is longer than columns 2-5, so the column after it
! (9) takes the place of column 6: blank on an initial line, the
! continuation mark on a continuation line.
!
! REQUIRES: flang_directives
! RUN: rm -rf %t && mkdir -p %t/plugin %t/omp
! RUN: %fc -fc1 %flangFc1Directives -ffixed-form -emit-fir \
! RUN:   -module-dir %t/plugin %s -o %t/plugin.fir
! RUN: FileCheck %s < %t/plugin.fir
! RUN: FileCheck %s --check-prefix=NOOMP < %t/plugin.fir
! RUN: %fc -fc1 %flangFc1Directives -ffixed-form -fopenmp \
! RUN:   -emit-fir -module-dir %t/omp %s -o %t/omp.fir
! RUN: FileCheck %s < %t/omp.fir
! RUN: FileCheck %s --check-prefix=OMP < %t/omp.fir
! RUN: %fc -fc1 -ffixed-form -fsyntax-only -module-dir %t \
! RUN:   %s 2>&1 | FileCheck %s --check-prefix=NOPLUGIN --allow-empty

      module fixed_rules
      implicit none
      real g
      real a
      common /blk/ a
c$enzyme inactive(g)
*$ENZYME inactive(
c$enzyme+ /blk/)
!$enzyme custom_rule(f, augmented=f_aug,
!$enzyme1 reverse=f_rev)
      contains
      subroutine f(x, y)
      real x, y
      y = 2.0 * x
      end subroutine
      subroutine f_aug(x, dx, y, dy)
      real x, dx, y, dy
      call f(x, y)
      end subroutine
      subroutine f_rev(x, dx, y, dy)
      real x, dx, y, dy
      dx = dx + 2.0 * dy
      dy = 0.0
      end subroutine
      subroutine scale(x)
      real x
c$    x = 3.0 * x
      x = a * x
      end subroutine
      end module

! CHECK-DAG: fir.global @_QMfixed_rulesEg {enzyme.inactive} : f32
! CHECK-DAG: fir.global weak @__enzyme_inactive_global._QMfixed_rulesEg
! CHECK-DAG: fir.global common @blk_({{.*}}enzyme.inactive
! CHECK-DAG: fir.global weak @__enzyme_inactive_global.blk_
! CHECK-DAG: func.func @_QMfixed_rulesPf({{.*}}enzyme.custom_rule = {augmented = @_QMfixed_rulesPf_aug, reverse = @_QMfixed_rulesPf_rev}
! CHECK-DAG: fir.global weak @__enzyme_register_gradient._QMfixed_rulesPf

! OMP-LABEL: func.func @_QMfixed_rulesPscale(
! OMP: arith.constant 3.000000e+00 : f32
! NOOMP-LABEL: func.func @_QMfixed_rulesPscale(
! NOOMP-NOT: arith.constant 3.000000e+00 : f32
! NOOMP: return

! NOPLUGIN-NOT: {{warning|error}}
