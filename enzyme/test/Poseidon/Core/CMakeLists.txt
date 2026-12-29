# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-core
  "Running Poseidon core regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-core PROPERTIES FOLDER "Tests")
