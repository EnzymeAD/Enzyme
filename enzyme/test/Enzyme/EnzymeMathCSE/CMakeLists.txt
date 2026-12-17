# Run regression and unit tests
add_lit_testsuite(
  check-enzyme-mathcse
  "Running enzyme math-cse tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${ENZYME_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-enzyme-mathcse PROPERTIES FOLDER "Tests")
