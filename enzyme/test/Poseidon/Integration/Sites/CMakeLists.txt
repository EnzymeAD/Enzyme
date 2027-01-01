# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-integration-sites
  "Running Poseidon site integration tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(
  check-poseidon-integration-sites
  PROPERTIES FOLDER "Tests")
