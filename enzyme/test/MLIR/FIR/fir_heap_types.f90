! The enzyme-fir-type-annotations pass types heap allocations (fir.allocmem,
! e.g. of an ALLOCATABLE) of REAL, INTEGER, LOGICAL and COMPLEX data at every
! offset: flang's code generation keeps the attribute on the call to
! aligned_alloc that the allocation becomes. CHARACTER and derived-type
! allocations stay untyped.
!
! REQUIRES: flang_enzyme_mlir
! RUN: mkdir -p %t.mod
! RUN: %flang_enzyme -module-dir %t.mod -O0 -emit-llvm %s -o - | FileCheck %s
! RUN: %flang_enzyme -module-dir %t.mod -mmlir -enzyme-fir-heap-types=false -O0 -emit-llvm %s -o - | FileCheck %s --check-prefix=NOHEAP

! CHECK-LABEL: define void @_QMheap_typesPheaps(
! CHECK: call ptr @aligned_alloc(i64 64, i64 %{{[0-9]+}}), !enzyme_type ![[R8:[0-9]+]]
! CHECK: call ptr @aligned_alloc(i64 64, i64 %{{[0-9]+}}), !enzyme_type ![[R4:[0-9]+]]
! CHECK: call ptr @aligned_alloc(i64 64, i64 %{{[0-9]+}}), !enzyme_type ![[R4]]
! CHECK: call ptr @aligned_alloc(i64 64, i64 %{{[0-9]+}}), !enzyme_type ![[INT:[0-9]+]]
! CHECK: call ptr @aligned_alloc(i64 64, i64 %{{[0-9]+}}), !enzyme_type ![[INT]]
! CHECK: call ptr @aligned_alloc(i64 64, i64 %{{[0-9]+}}){{$}}
! CHECK-DAG: ![[R8]] = !{!"Unknown", i32 -1, ![[R8P:[0-9]+]]}
! CHECK-DAG: ![[R8P]] = !{!"Pointer", i32 -1, ![[D:[0-9]+]]}
! CHECK-DAG: ![[D]] = !{!"Float@double"}
! CHECK-DAG: ![[R4]] = !{!"Unknown", i32 -1, ![[R4P:[0-9]+]]}
! CHECK-DAG: ![[R4P]] = !{!"Pointer", i32 -1, ![[F:[0-9]+]]}
! CHECK-DAG: ![[F]] = !{!"Float@float"}
! CHECK-DAG: ![[INT]] = !{!"Unknown", i32 -1, ![[INTP:[0-9]+]]}
! CHECK-DAG: ![[INTP]] = !{!"Pointer", i32 -1, ![[I:[0-9]+]]}
! CHECK-DAG: ![[I]] = !{!"Integer"}
! NOHEAP-LABEL: define void @_QMheap_typesPheaps(
! NOHEAP-NOT: @aligned_alloc({{.*}}!enzyme_type
! NOHEAP: ret void

module heap_types
  use, intrinsic :: iso_fortran_env, only: int64, real32, real64
  implicit none
  public
  type :: rec
    real(real64) :: a
    integer :: k
  end type rec
  interface
    subroutine use_all(r8, r4, c4, i8, l4, ch, rs)
      import :: rec, int64, real32, real64
      implicit none
      real(real64), intent(in) :: r8(:,:)
      real(real32), intent(in) :: r4(:)
      complex(real32), intent(in) :: c4(:)
      integer(int64), intent(in) :: i8(:)
      logical, intent(in) :: l4(:)
      character(len=8), intent(in) :: ch(:)
      type(rec), intent(in) :: rs(:)
    end subroutine use_all
  end interface
contains
  subroutine heaps(n, m)
    integer, intent(in) :: n, m
    real(real64), allocatable :: r8(:,:)
    real(real32), allocatable :: r4(:)
    complex(real32), allocatable :: c4(:)
    integer(int64), allocatable :: i8(:)
    logical, allocatable :: l4(:)
    character(len=8), allocatable :: ch(:)
    type(rec), allocatable :: rs(:)
    allocate(r8(n,m), r4(n), c4(n), i8(n), l4(n), ch(n), rs(n))
    call use_all(r8, r4, c4, i8, l4, ch, rs)
  end subroutine heaps
end module heap_types
