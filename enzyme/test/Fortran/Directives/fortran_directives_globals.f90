! !$enzyme inactive next to globals that Enzyme differentiates through,
! LLVM route:
! - a COMMON block written by an active procedure (MITgcm's state), while
!   timer_start, which writes another COMMON block, is inactive;
! - a SAVEd local, which flang emits as an internal global (ICON's saved
!   pointers).
! The forward derivatives are a = 2 and s = 2.
!
! REQUIRES: flang_directives, flangenzyme
! RUN: %fc %flangDirectives -O0 %loadFlangEnzyme -mllvm -enzyme-global-activity %loadFortran %s -o %t0 && %t0 | FileCheck %s
! RUN: %fc %flangDirectives -O2 %loadFlangEnzyme -mllvm -enzyme-global-activity %loadFortran %s -o %t2 && %t2 | FileCheck %s

! allow(procedure-not-in-module)
subroutine step(x)
  implicit none
  real, intent(in) :: x
  real :: a, b
  ! allow(common-block)
  common /state/ a, b
  call timer_start()
  b = a * x
end subroutine step

! allow(procedure-not-in-module)
subroutine timer_start()
  implicit none
  !$enzyme inactive
  real :: t
  ! allow(common-block)
  common /timers/ t
  t = t + 1.0
end subroutine timer_start

! allow(procedure-not-in-module)
real function cost(x)
  implicit none
  real, intent(in) :: x
  real :: a, b
  ! allow(common-block)
  common /state/ a, b
  call step(x)
  cost = b
end function cost

module m
  implicit none
  public
contains
  real function f(x)
    real, intent(in) :: x
    real, save :: s = 2.0
    f = x * s
  end function f
end module m

program main
  use m, only: f
  implicit none
  real :: a, b, x, dx
  ! allow(common-block)
  common /state/ a, b
  real, external :: cost, f__enzyme_fwddiff
  a = 2.0
  x = 3.0
  dx = 1.0
  print "(F5.1)", f__enzyme_fwddiff(cost, x, dx)
  print "(F5.1)", f__enzyme_fwddiff(f, x, dx)
end program main

! CHECK: 2.0
! CHECK-NEXT: 2.0
