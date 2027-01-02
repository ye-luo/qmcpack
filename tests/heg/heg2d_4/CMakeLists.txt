  qmc_run_and_check(
    BASE_NAME deterministic-heg2d_4_ae-sd_jas-deriv
    BASE_DIR "${qmcpack_SOURCE_DIR}/tests/heg/heg2d_4"
    INPUT_FILE deriv.xml
    CHECK_SCRIPT check_deriv.py)

  qmc_run_and_check(
    BASE_NAME deterministic-heg2d_4_ae-sd_jas-grad_lap
    BASE_DIR "${qmcpack_SOURCE_DIR}/tests/heg/heg2d_4"
    INPUT_FILE grad_lap.xml
    CHECK_SCRIPT check_grad_lap.py)


get_property(CURRENT_TESTS DIRECTORY PROPERTY TESTS)
add_labels_for_tests("${CURRENT_TESTS}")
