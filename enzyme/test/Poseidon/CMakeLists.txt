add_subdirectory(Core)
add_subdirectory(Model)
add_subdirectory(Sites)
if(TARGET ClangEnzyme-${LLVM_VERSION_MAJOR})
  list(APPEND ENZYME_TEST_DEPS ClangEnzyme-${LLVM_VERSION_MAJOR})
  add_subdirectory(Integration)
endif()

# Run regression and unit tests
add_lit_testsuite(
  check-poseidon
  "Running Poseidon regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${ENZYME_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon PROPERTIES FOLDER "Tests")
