# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-matmul
  "Running Poseidon matrix product regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-matmul PROPERTIES FOLDER "Tests")
