# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-sites
  "Running Poseidon site regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-sites PROPERTIES FOLDER "Tests")
