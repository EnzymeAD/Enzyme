# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-targets
  "Running Poseidon target regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-targets PROPERTIES FOLDER "Tests")
