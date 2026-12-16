! REQUIRES: flangenzyme_lld
! UNSUPPORTED: ifx
! RUN: rm -rf %t.mods && mkdir -p %t.mods
! RUN: %fc -O2 -flto=full %flangEnzymeConfig %loadFortran -module-dir %t.mods -Wl,-mllvm,-enzyme-global-activity=1 %s -o %t1 && %t1 | FileCheck %s

! An array assignment between two REAL(8) members of a large mixed COMMON
! block, which flang lowers to _FortranAAssignSimple even at -O2.

! allow(C092)
subroutine f(x, y)
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  real(real64), intent(in) :: x
  real(real64), intent(out) :: y
  character(len=512) :: fnames(8)
  real(real64) :: a(100), b(100)
  integer :: n
  ! allow(OB011)
  common /blk/ fnames, a, b, n
  a = x
  b = a
  y = sum(b) * x
end subroutine f

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_dup, enzyme_autodiff
  implicit none
  external :: f
  real(real64) :: x, dx, y, dy
  x = 2
  dx = 0
  y = 0
  dy = 1
  call enzyme_autodiff(f, enzyme_dup, x, dx, enzyme_dup, y, dy)
  ! y = 100 * x * x
  print *, int(y)
  print *, int(dx)
end program main

! CHECK: 400
! CHECK-NEXT: 400
