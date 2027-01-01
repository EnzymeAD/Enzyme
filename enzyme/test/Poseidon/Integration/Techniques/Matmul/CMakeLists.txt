# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-integration-matmul
  "Running Poseidon matrix product integration tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(
  check-poseidon-integration-matmul
  PROPERTIES FOLDER "Tests")
