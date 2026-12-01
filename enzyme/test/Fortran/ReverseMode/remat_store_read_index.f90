! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: rm -rf %t.mods && mkdir -p %t.mods
! RUN: %fc -flto -O1 -c %loadFortran -module-dir %t.mods %s -o %t.bc
! RUN: %opt %loadEnzyme -passes="preserve-nvvm,enzyme,preserve-nvvm-end" %t.bc -o %t.ll
! RUN: %fc -flto -O2 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O1 %loadFortran %loadFlangEnzyme -module-dir %t.mods %s -o %t2 && %t2 | FileCheck %s %}

! An index read from a string selects the element of a local array to set, as
! in MITgcm's ctrl_map_ini_genarr.F:
!   READ(xx_genarr3d_file(iarr)(7:7),*) iPtr
!   IF ( iPtr.GE.1 .AND. iPtr.LE.PTRACERS_numInUse ) igen_ptr(iPtr) = iarr
! The reverse pass replays the store into igen and needs the index for it.
! Without that, Enzyme fails with "Illegal replace ficticious phi".
!
! At -O0 flang loads iptr again for the index, which avoids the problem, so the
! file is compiled with -O1.

module read_index
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  private
  public :: cost_fn

  character(len=8) :: name = "xx_ptr2 "

contains

  subroutine set_ptr(x, first, k)
    real(real64), intent(inout) :: x
    integer, intent(in) :: first
    integer, intent(out) :: k
    integer :: iptr
    integer :: igen(2)
    igen(1) = 0
    igen(2) = 0
    igen(first) = 1
    read(name(7:7), *) iptr
    if (iptr >= 1 .and. iptr <= 2) then
      igen(iptr) = 1
    else if (igen(1) > 0) then
      iptr = 0
    end if
    k = igen(2) + iptr
    if (igen(2) > 0) x = x * x
  end subroutine set_ptr

  subroutine cost_fn(cost, x, k)
    real(real64), intent(out) :: cost
    real(real64), intent(inout) :: x
    integer, intent(out) :: k
    !dir$ noinline
    call set_ptr(x, 1, k)
    cost = x * x
  end subroutine cost_fn

end module read_index

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_autodiff, enzyme_const, enzyme_dup
  use read_index, only: cost_fn
  implicit none
  real(real64) :: x, dx, cost, dcost
  integer :: k

  x = 3.0_real64
  dx = 0.0_real64
  cost = 0.0_real64
  dcost = 1.0_real64
  call enzyme_autodiff(cost_fn, enzyme_dup, cost, dcost, &
                       enzyme_dup, x, dx, enzyme_const, k)
  ! iptr = 2 sets igen(2), so x is squared twice: cost = x**4.
  write(*, "(a,f7.2,a,i0)") "dx = ", dx, " k = ", k
end program main

! CHECK: dx =  108.00 k = 3
