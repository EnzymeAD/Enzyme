# Run regression and unit tests
add_lit_testsuite(
  check-poseidon
  "Running Poseidon regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  LLVMEnzyme-${LLVM_VERSION_MAJOR}
  ARGS
  -v)

set_target_properties(check-poseidon PROPERTIES FOLDER "Tests")
