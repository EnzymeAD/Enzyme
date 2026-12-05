! The FlangEnzymeMLIR plugin's enzyme-fir-type-annotations pass gives each
! dummy argument passed by descriptor (assumed-shape, assumed-rank,
! ALLOCATABLE and POINTER dummies) an "enzyme_type" attribute with the layout
! of the descriptor (CFI_cdesc_t): the base address a Pointer, the rest of the
! header Integer, and the lower bound, extent and stride of each dim Integer
! if the rank is known. The data the base address points to is not typed: the
! actual argument may be a section of a component, which other data of other
! types follow. Nor is a dummy not passed by descriptor, or the dummy of an
! external procedure that is only declared.
!
! REQUIRES: flang_enzyme_mlir
! RUN: mkdir -p %t.mod
! RUN: %flang_enzyme -module-dir %t.mod -O0 -emit-llvm %s -o - | FileCheck %s
! RUN: %flang_enzyme -module-dir %t.mod -O2 -emit-llvm %s -o - | FileCheck %s --check-prefix=O2

! CHECK-LABEL: define void @_QMfir_arg_descriptorsPshapes(
! A rank-1 assumed-shape REAL dummy: one dim.
! CHECK-SAME: ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,32]:Integer, [-1,40]:Integer}" %0,
! A rank-2 ALLOCATABLE REAL(real64) dummy: two dims.
! CHECK-SAME: ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,32]:Integer, [-1,40]:Integer, [-1,48]:Integer, [-1,56]:Integer, [-1,64]:Integer}" %1,
! An assumed-rank dummy: the header only.
! CHECK-SAME: ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" %2,
! A scalar by reference: not annotated.
! CHECK-SAME: ptr noalias %3,
! An array of a derived type: the dims, but not the addendum after them.
! CHECK-SAME: ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,32]:Integer, [-1,40]:Integer}" %4,
! A scalar POINTER: the header only.
! CHECK-SAME: ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" %5,
! A polymorphic rank-3 dummy.
! CHECK-SAME: ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,32]:Integer, [-1,40]:Integer, [-1,48]:Integer, [-1,56]:Integer, [-1,64]:Integer, [-1,72]:Integer, [-1,80]:Integer, [-1,88]:Integer}" %6)
! O2-LABEL: define void @_QMfir_arg_descriptorsPshapes(
! O2-SAME: "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer, [-1,16]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,32]:Integer, [-1,40]:Integer}" %0,
!
! CHECK: declare void @ext_(ptr)
module fir_arg_descriptors
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  public
  type :: t
    real :: a
    integer :: n
  end type t
  interface
    subroutine ext(x)
      implicit none
      real, intent(in) :: x(:)
    end subroutine ext
  end interface
contains
  subroutine shapes(a, b, c, x, d, p, s)
    real, intent(in) :: a(:)
    real(real64), allocatable, intent(inout) :: b(:,:)
    real, intent(in) :: c(..)
    real, intent(in) :: x
    type(t), intent(in) :: d(:)
    real, pointer, intent(in) :: p
    class(t), intent(in) :: s(:,:,:)
    call ext(a)
  end subroutine shapes
end module fir_arg_descriptors
