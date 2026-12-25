# Run regression and unit tests
if(TARGET ClangEnzyme-${LLVM_VERSION_MAJOR})
  add_lit_testsuite(
    check-poseidon
    "Running Poseidon regression tests"
    ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS
    ${ENZYME_TEST_DEPS}
    ClangEnzyme-${LLVM_VERSION_MAJOR}
    ARGS
    -v)

  set_target_properties(check-poseidon PROPERTIES FOLDER "Tests")
endif()
