# Run regression and unit tests
add_lit_testsuite(
  check-enzyme-skip-zero-adjoint-loops
  "Running enzyme skip-zero-adjoint-loops tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${ENZYME_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-enzyme-skip-zero-adjoint-loops PROPERTIES FOLDER "Tests")
