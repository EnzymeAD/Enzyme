# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-model
  "Running Poseidon model regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-model PROPERTIES FOLDER "Tests")
