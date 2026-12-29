# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-integration-tools
  "Running Poseidon tool integration tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(
  check-poseidon-integration-tools
  PROPERTIES FOLDER "Tests")
