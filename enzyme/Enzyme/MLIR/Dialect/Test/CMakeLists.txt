set(LLVM_TARGET_DEFINITIONS TestOps.td)
mlir_tablegen(TestOps.h.inc -gen-op-decls)
mlir_tablegen(TestOps.cpp.inc -gen-op-defs)
mlir_tablegen(TestOpsDialect.h.inc -gen-dialect-decls -dialect=test)
mlir_tablegen(TestOpsDialect.cpp.inc -gen-dialect-defs -dialect=test)
add_public_tablegen_target(MLIREnzymeTestOpsIncGen)

add_mlir_library(
  MLIREnzymeTestDialect
  TestDialect.cpp
  DEPENDS
  MLIREnzymeTestOpsIncGen
  MLIRAutoDiffOpInterfaceIncGen
  LINK_LIBS
  PUBLIC
  MLIRBytecodeOpInterface
  MLIRIR
  MLIREnzymeAutoDiffInterface)
