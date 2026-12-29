# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-tools
  "Running Poseidon tool regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-tools PROPERTIES FOLDER "Tests")
