! The FlangEnzymeMLIR plugin's enzyme-fir-type-annotations pass gives module
! variables and scalar dummy arguments of a derived type the types of their
! components. LLVM IR keeps neither: a load of the INTEGER component is an
! untyped i32. An INTEGER is typed at every byte, and a type larger than
! -enzyme-max-type-offset stays unknown.
!
! REQUIRES: flang_enzyme_mlir
! RUN: mkdir -p %t.mod
! RUN: %flang_enzyme -module-dir %t.mod -O1 -emit-llvm %s -o - | FileCheck %s
!
! CHECK-DAG: @_QMconfigsEcfg = {{.*}}!enzyme_type ![[CFG:[0-9]+]]
! CHECK-DAG: ![[CFG]] = !{!"Unknown", i32 -1, ![[CFGP:[0-9]+]]}
! CHECK-DAG: ![[CFGP]] = !{!"Pointer", i32 0, ![[DBL:[0-9]+]], i32 8, ![[INT:[0-9]+]], i32 9, ![[INT]], i32 10, ![[INT]], i32 11, ![[INT]], i32 16, ![[DBL]], i32 24, ![[PTR:[0-9]+]], i32 32, ![[INT]]
! CHECK-DAG: ![[DBL]] = !{!"Float@double"}
! CHECK-DAG: ![[INT]] = !{!"Integer"}
! CHECK-DAG: ![[PTR]] = !{!"Pointer"}
! CHECK-DAG: @_QMconfigsElarge = {{.*}}zeroinitializer{{(, align [0-9]+)?$}}
!
! CHECK-DAG: define void @_QMconfigsPby_reference(ptr {{[^%]*}}"enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,16]:Float@double, [-1,24]:Pointer
! CHECK-DAG: define void @_QMconfigsPby_descriptor(ptr {{[^%]*}}"enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double, [-1,0,8]:Integer, [-1,0,9]:Integer, [-1,0,10]:Integer, [-1,0,11]:Integer, [-1,0,16]:Float@double
module configs
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  type :: config
    real(real64) :: a
    integer :: mode
    real(real64) :: b
    real(real64), pointer :: w(:)
  end type config
  type :: big
    real(real64) :: x(1000)
    integer :: n
  end type big
  type(config), target :: cfg
  type(big) :: large
contains
  subroutine by_reference(c)
    type(config), intent(inout) :: c
    if (c%mode == 1) c%a = c%b
  end subroutine by_reference
  subroutine by_descriptor(c)
    type(config), pointer, intent(in) :: c
    if (c%mode == 1) c%a = c%b
  end subroutine by_descriptor
end module configs
