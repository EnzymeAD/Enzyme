# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-integration-profile
  "Running Poseidon profile integration tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(
  check-poseidon-integration-profile
  PROPERTIES FOLDER "Tests")
