# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-algebraic
  "Running Poseidon algebraic rewrite regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-algebraic PROPERTIES FOLDER "Tests")
