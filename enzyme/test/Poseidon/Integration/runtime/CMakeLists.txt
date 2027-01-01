# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-integration-runtime
  "Running Poseidon runtime integration tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(
  check-poseidon-integration-runtime
  PROPERTIES FOLDER "Tests")
