! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: if [ %llvmver -lt 24 ]; then %fc -flto -O3 -mllvm -force-vector-width=2 %loadFortran %s -S -o - | FileCheck %s --check-prefix=IR; fi
! RUN: %fc -flto -O3 -mllvm -force-vector-width=2 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -o %t.ll && %fc -flto -O3 %t.ll -o %t1 && %t1 | FileCheck %s

! The loop vectorizer turns x**k with an integer k into llvm.powi on a vector
! with a scalar exponent (LLVM 23 and earlier; LLVM 24+ scalarizes the powi
! call instead, so the IR check only runs there).
! IR: call {{.*}}<2 x double> @llvm.powi.v2f64.i32(<2 x double>

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff
  implicit none
  integer, parameter :: n = 1024
  integer :: i, k
  real(real64) :: x(n), dx(n), y(n), dy(n)

  k = 3
  do i = 1, n
    x(i) = 1.0_real64 + 1.0e-3_real64 * i
  end do
  dx(:) = 0.0_real64
  dy(:) = 1.0_real64
  call enzyme_autodiff(powers, enzyme_const, n, enzyme_dup, x, dx, &
                       enzyme_dup, y, dy, enzyme_const, k)
  ! d/dx x**3 = 3 x**2
  write(*,"(f8.4)") dx(1)
  write(*,"(f8.4)") dx(n)

contains

  subroutine powers(n, x, y, k)
    integer, intent(in) :: n, k
    real(real64), intent(in) :: x(n)
    real(real64), intent(out) :: y(n)
    integer :: i
    do i = 1, n
      y(i) = x(i) ** k
    end do
  end subroutine powers

end program main

! CHECK: 3.0060
! CHECK-NEXT: 12.2897
