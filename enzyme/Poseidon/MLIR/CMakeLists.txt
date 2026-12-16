# poseidon-mlir-opt: Poseidon's rewriting of floating-point chains, on MLIR.
# It uses the MLIR that the top-level CMakeLists finds, the same one Enzyme's
# own MLIR code is built against.
if(NOT MLIR_FOUND)
  message(
    FATAL_ERROR "POSEIDON_MLIR needs MLIR: build LLVM with it, or set MLIR_DIR")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Poseidon)
add_public_tablegen_target(MLIRPoseidonPassIncGen)

add_mlir_library(
  MLIRPoseidonTransforms
  HerbieResults.cpp
  PoseidonRewrite.cpp
  PARTIAL_SOURCES_INTENDED
  DEPENDS
  MLIRPoseidonPassIncGen
  LINK_LIBS
  PUBLIC
  LLVMSupport
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect)
# The Herbie runner's headers, named from Poseidon's source directory.
target_include_directories(
  MLIRPoseidonTransforms
  PRIVATE ${POSEIDON_SOURCE_DIR})

# The tool links the Herbie runner the plugin links (../CMakeLists.txt).
add_llvm_executable(poseidon-mlir-opt poseidon-mlir-opt.cpp
                    $<TARGET_OBJECTS:poseidon_herbie> PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(poseidon-mlir-opt)
target_link_libraries(
  poseidon-mlir-opt
  PRIVATE MLIRPoseidonTransforms MLIROptLib MLIRTransforms)

install(TARGETS poseidon-mlir-opt RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
