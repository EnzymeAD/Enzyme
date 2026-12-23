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

! CHECK-LABEL: define void @heaps_(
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
! NOHEAP-LABEL: define void @heaps_(
! NOHEAP-NOT: @aligned_alloc({{.*}}!enzyme_type
! NOHEAP: ret void

module heap_types
  type :: rec
    real(8) :: a
    integer :: k
  end type
end module
subroutine heaps(n, m)
  use heap_types
  integer :: n, m
  real(8), allocatable :: r8(:,:)
  real(4), allocatable :: r4(:)
  complex(4), allocatable :: c4(:)
  integer(8), allocatable :: i8(:)
  logical, allocatable :: l4(:)
  character(len=8), allocatable :: ch(:)
  type(rec), allocatable :: rs(:)
  external :: use
  allocate(r8(n,m), r4(n), c4(n), i8(n), l4(n), ch(n), rs(n))
  call use(r8, r4, c4, i8, l4, ch, rs)
end subroutine
