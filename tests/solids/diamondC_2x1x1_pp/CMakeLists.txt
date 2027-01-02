list(APPEND DIAMOND2_SCALARS "totenergy" "-21.668293 0.015")
list(APPEND DIAMOND2_SCALARS "kinetic" "20.065151 0.06")
list(APPEND DIAMOND2_SCALARS "potential" "-41.733377 0.055")
list(APPEND DIAMOND2_SCALARS "eeenergy" "-5.428561 0.012")
list(APPEND DIAMOND2_SCALARS "ionion" "-25.5513269 0.001")
list(APPEND DIAMOND2_SCALARS "localecp" "-12.29402 0.06")
list(APPEND DIAMOND2_SCALARS "nonlocalecp" "1.540530 0.025")
list(APPEND DIAMOND2_SCALARS "samples" "32000 0.0")
#  LIST(APPEND DIAMOND2_SCALARS "flux" "0.0 0.7")

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

# 16 batches of 1 walker each
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmcbatch.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

# pw test 16 batches of 1 walker each
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_pw_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmcbatch_pw.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

# 4 batches of 4 walkers
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_4b_pp-sd_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmcbatch_4b.in.xml
  THREADS 4
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

# 4 batches of 4 walkers with asynchronous WF computation
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_4b_pp-sd_jas-vmcbatch_asynctwf
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmcbatch_4b_asynctwf.in.xml
  THREADS 4
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_4b_pp-sdbatch_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_sdbatch_vmcbatch_4b.in.xml
  THREADS 4
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_delayed_update_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_delayedupdate.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_delayed_update_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_delayedupdate_batch.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_hybridrep_pp-sd_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_hybridrep.in.xml
  THREADS 4
  SERIES 0
  SCALAR_VALUES DIAMOND2_SCALARS # VMC
)

# Reference DMC run in qmc-ref "-21.844975 0.001113"
list(APPEND DIAMOND2_DMC_SCALARS "totenergy" "-21.844975 0.02")
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-dmcbatch
  BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  INPUT_FILE qmc_short_vmc_dmc_batched.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS)
add_test_check_variable_population(short-diamondC_2x1x1_pp-sd_jas-dmcbatch-r1-t16 qmc_short_vmc_dmc_batched.s001.dmc.dat)

# 1 rank 4 threads 16 walkers (4 crowds of 4 walkers)
list(APPEND DIAMOND2_DMC_SCALARS "totenergy" "-21.844975 0.02")
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_4r_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc_4r.in.xml
  THREADS 4
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS # DMC
)

#16 batches of 16 walkers in one rank
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-vmcbatch_dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmcbatch_dmcbatch.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS # DMC
)

#4 batches of 16 walkers in one rank, batched slater det
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_4b_pp-sdbatch_jas-vmcbatch_dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_sdbatch_vmcbatch_dmcbatch.in.xml
  THREADS 4
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS # DMC
)

# 4 batches of 16 walkers over 4 ranks
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_4r_pp-sd_jas-vmcbatch_dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmcbatch_dmcbatch_4r.in.xml
  PROCS 4
  THREADS 4
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS # DMC
)

list(APPEND DIAMOND2_DMC_SCALARS "totenergy" "-21.844975 0.01")
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-dmc_reconf
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc_reconf.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-dmcbatch_reconf
  BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  INPUT_FILE qmc_short_vmc_dmc_reconf_batched.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_SCALARS)
add_test_check_fixed_population(short-diamondC_2x1x1_pp-sd_jas-dmcbatch_reconf-r1-t16
                               qmc_short_vmc_dmc_reconf_batched.s001.dmc.dat 256)

# Reference DMC run as qmc-ref -21.858821 +/- 0.001207 with 2500 blocks
list(APPEND DIAMOND2_DMC_DLA_SCALARS "totenergy" "-21.858821 0.012")
qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-dmc_dla
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc_dla.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_DLA_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_pp-sd_jas-dmcbatch_dla
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc_dla_batch.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_DLA_SCALARS # DMC
)

# Excited state

list(APPEND DIAMOND2_EXCITED_SCALARS "totenergy" "-21.40982133 0.007277")
list(APPEND DIAMOND2_EXCITED_SCALARS "kinetic" "20.05962779 0.043556")
list(APPEND DIAMOND2_EXCITED_SCALARS "potential" "-41.46944912 0.044609")
list(APPEND DIAMOND2_EXCITED_SCALARS "eeenergy" "-5.45766881 0.012243")
list(APPEND DIAMOND2_EXCITED_SCALARS "ionion" "-25.55132697 0.00001")
list(APPEND DIAMOND2_EXCITED_SCALARS "localecp" "-12.00533349 0.051348")
list(APPEND DIAMOND2_EXCITED_SCALARS "nonlocalecp" "1.54488016 0.018282")
list(APPEND DIAMOND2_EXCITED_SCALARS "samples" "32000 0.0")

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_excited_pp-sd_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_excited.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_EXCITED_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_excited_pp-sd_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_excited_batch.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES DIAMOND2_EXCITED_SCALARS # VMC
)

list(APPEND DIAMOND2_DMC_EXCITED_SCALARS "totenergy" "-21.60824284 0.011552")

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_excited_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc_excited.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_EXCITED_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME short-diamondC_2x1x1_excited_pp-sd_jas-dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_short_vmc_dmc_excited_batch.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES DIAMOND2_DMC_EXCITED_SCALARS # DMC
)

#
# Long tests
#

list(APPEND LONG_DIAMOND2_SCALARS "totenergy" "-21.668293 0.00023")
list(APPEND LONG_DIAMOND2_SCALARS "samples" "30720000 0.0")
list(APPEND LONG_DIAMOND2_SCALARS "flux" "0.0 0.1")

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES LONG_DIAMOND2_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_batch.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES LONG_DIAMOND2_SCALARS # VMC
)

# Reference DMC run in qmc-ref "-21.844975 0.001113"
list(APPEND LONG_DIAMOND2_DMC_SCALARS "totenergy" "-21.844975 0.002879")
qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_vmc_dmc.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-dmcbatch
  BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  INPUT_FILE qmc_long_vmc_dmc_batched.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_SCALARS)
add_test_check_variable_population(long-diamondC_2x1x1_pp-sd_jas-dmcbatch-r1-t16 qmc_long_vmc_dmc_batched.s001.dmc.dat)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-dmc_reconf
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_vmc_dmc_reconf.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-dmcbatch_reconf
  BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  INPUT_FILE qmc_long_vmc_dmc_reconf_batched.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_SCALARS)
add_test_check_fixed_population(long-diamondC_2x1x1_pp-sd_jas-dmcbatch_reconf-r1-t16
                               qmc_long_vmc_dmc_reconf_batched.s001.dmc.dat 256)

# Reference DMC run as qmc-ref -21.858821 +/- 0.001207 with 2500 blocks
list(APPEND LONG_DIAMOND2_DMC_DLA_SCALARS "totenergy" "-21.858821 0.0038")
qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-dmc_dla
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_vmc_dmc_dla.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_DLA_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_pp-sd_jas-dmcbatch_dla
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_vmc_dmc_dla_batch.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_DLA_SCALARS # DMC
)

# Excited state
list(APPEND LONG_DIAMOND2_EXCITED_SCALARS "totenergy" "-21.40982133 0.000246")
list(APPEND LONG_DIAMOND2_EXCITED_SCALARS "samples" "30720000 0.0")
list(APPEND LONG_DIAMOND2_EXCITED_SCALARS "flux" "0.02048760 0.258691")

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_excited_pp-sd_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_excited.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES LONG_DIAMOND2_EXCITED_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_excited_pp-sd_jas-vmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_excited_batch.in.xml
  THREADS 16
  SERIES 0
  SCALAR_VALUES LONG_DIAMOND2_EXCITED_SCALARS # VMC
)

list(APPEND LONG_DIAMOND2_DMC_EXCITED_SCALARS "totenergy" "-21.60824284 0.003812")
qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_excited_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_vmc_dmc_excited.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_EXCITED_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME long-diamondC_2x1x1_excited_pp-sd_jas-dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE qmc_long_vmc_dmc_excited_batch.in.xml
  THREADS 16
  SERIES 1
  SCALAR_VALUES LONG_DIAMOND2_DMC_EXCITED_SCALARS # DMC
)

#
# Deterministic tests
#

# VMC RUN
  if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_SCALARS "totenergy" "-22.30530591 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "kinetic" "19.25965947 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "potential" "-41.56496539 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "eeenergy" "-7.25691718 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "localecp" "-10.85078393 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "nonlocalecp" "2.09406269 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "samples" "9.00000000 0.0")
    list(APPEND DET_DIAMOND2_SCALARS "kecorr" "0.030264591387 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "flux" "-5.34634371 0.000001")
  else()
    list(APPEND DET_DIAMOND2_SCALARS "totenergy" "-22.30137564 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "kinetic" "19.26597773 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "potential" "-41.56735337 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "eeenergy" "-7.25613869 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "localecp" "-10.85686146 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "nonlocalecp" "2.09697376 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "samples" "9.00000000 0.0")
    list(APPEND DET_DIAMOND2_SCALARS "kecorr" "0.030264591387 0.000001")
    list(APPEND DET_DIAMOND2_SCALARS "flux" "-5.36609515 0.000001")
  endif()

  #  QMC_RUN_AND_CHECK(deterministic-diamondC_2x1x1_pp-vmcbatch_sdj
  #                    "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  #                    det_qmc
  #                    det_qmc_vmcbatch.in.xml
  #                    1 1
  #                    TRUE
  #                    0 DET_DIAMOND2_SCALARS # VMC
  #                    )


qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_SCALARS # VMC
)

  if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "totenergy" "-20.89973004 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "kinetic" "19.81049790 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "potential" "-40.71022794 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "eeenergy" "-4.88692549 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "localecp" "-12.28339508 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "nonlocalecp" "2.01141941 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "samples" "9.00000000 0.0")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "flux" "-4.27897265 0.000001")
  else()
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "totenergy" "-20.90189047 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "kinetic" "19.80809983 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "potential" "-40.70999030 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "eeenergy" "-4.88666485 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "localecp" "-12.28329977 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "nonlocalecp" "2.01130109 0.000001")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "samples" "9.00000000 0.0")
    list(APPEND DET_DIAMOND2_EXCITED_SCALARS "flux" "-4.27513066 0.000001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_excited_pp-sd_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_excited.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_EXCITED_SCALARS # VMC
)

# VMC DELAYED-UPDATE
  if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "totenergy" "-20.85579955 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "kinetic" "18.87816831 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "potential" "-39.73396786 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "eeenergy" "-6.40433496 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "ionion" "-25.55132696 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "localecp" "-8.13713973 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "nonlocalecp" "0.35883380 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "samples" "9.00000000 0.0")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "flux" "-11.35285703 0.000001")
  else()
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "totenergy" "-20.84843442 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "kinetic" "18.88548675 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "potential" "-39.73392117 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "eeenergy" "-6.40426077 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "ionion" "-25.55132696 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "localecp" "-8.13722798 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "nonlocalecp" "0.35889454 0.000001")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "samples" "9.00000000 0.0")
    list(APPEND DET_DIAMOND2_DELAY_SCALARS "flux" "-11.36755182 0.000001")
  endif()

# Deterministic tests of delay 1-electron count
qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update1_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate1.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update2_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate2.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update3_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate3.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update4_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate4.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update5_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate5.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update6_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate6.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update7_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate7.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update8_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate8.in.xml
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

# Verify error abort when delay>electron count
qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_delayed_update9_jas-vmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_delayedupdate9.in.xml
  SHOULD_SUCCEED FALSE
  SERIES 0
  SCALAR_VALUES DET_DIAMOND2_DELAY_SCALARS # VMC
)

# DMC RUN
  if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_DMC_SCALARS "totenergy" "-21.03727496 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "kinetic" "22.67697372 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "potential" "-43.71424868 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "eeenergy" "-6.17624438 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "localecp" "-9.10929967 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "nonlocalecp" "-2.87737760 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "samples" "9.00000000 0.0")
  else()
    list(APPEND DET_DIAMOND2_DMC_SCALARS "totenergy" "-21.04527554 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "kinetic" "22.66901302 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "potential" "-43.71428856 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "eeenergy" "-6.17624150 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "localecp" "-9.10934270 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "nonlocalecp" "-2.87737733 0.000001")
    list(APPEND DET_DIAMOND2_DMC_SCALARS "samples" "9.00000000 0.0")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmc_dmc.in.xml
  SERIES 1
  SCALAR_VALUES DET_DIAMOND2_DMC_SCALARS # DMC
)

  if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "totenergy" "-20.05523691 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "kinetic" "24.80059874 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "potential" "-44.85583564 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "eeenergy" "-5.88258720 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "localecp" "-16.39537067 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "nonlocalecp" "2.97344902 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "samples" "9.00000000 0.0")
  else()
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "totenergy" "-20.06704958 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "kinetic" "24.78873011 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "potential" "-44.85577969 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "eeenergy" "-5.88258525 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "localecp" "-16.39536387 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "nonlocalecp" "2.97349622 0.000001")
    list(APPEND DET_DIAMOND2_DMC_EXCITED_SCALARS "samples" "9.00000000 0.0")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_excited_pp-sd_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmc_dmc_excited.in.xml
  SERIES 1
  SCALAR_VALUES DET_DIAMOND2_DMC_EXCITED_SCALARS # DMC
)

  if(QMC_COMPLEX)
    #Cycle 1
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "totenergy" "-22.04960550 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "kinetic" "19.21103957 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "potential" "-41.26064507 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "eeenergy" "-6.68404915 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "localecp" "-10.92578832 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "nonlocalecp" "1.90051926 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "flux" "-0.31336458 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "samples" "18.00000000 0.0")
    #Cycle 2
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "totenergy" "-21.30193945 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "kinetic" "19.77014450 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "potential" "-41.07208395 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "eeenergy" "-6.35882865 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "localecp" "-10.53492678 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "nonlocalecp" "1.37299835 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "flux" "-9.80949941 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "samples" "18.00000000 0.0")
  else()
    #Cycle 1
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "totenergy" "-22.05031517 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "kinetic" "19.21032487 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "potential" "-41.26064004 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "eeenergy" "-6.68404915 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "localecp" "-10.92578832 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "nonlocalecp" "1.90052429 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "flux" "-0.31141016 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS "samples" "18.00000000 0.0")
    #Cycle 2
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "totenergy" "-21.31090193 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "kinetic" "19.76117659 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "potential" "-41.07207852 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "eeenergy" "-6.35882865 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "localecp" "-10.53492678 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "nonlocalecp" "1.37300379 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "flux" "-9.79159774 0.000001")
    list(APPEND DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS "samples" "18.00000000 0.0")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_mwalkers.in.xml
  SERIES 0 1
  SCALAR_VALUES
    DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS # VMC cycle 1
    DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS # VMC cycle 2
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_jas-vmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_mwalkers.in.xml
  SERIES 0 1
  SCALAR_VALUES
    DET_DIAMOND2_VMC_BATCH_MWALKERS1_SCALARS # VMC cycle 1
    DET_DIAMOND2_VMC_BATCH_MWALKERS2_SCALARS # VMC cycle 2
)

  if(QMC_COMPLEX)
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "totenergy" "-21.77929369 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "kinetic" "22.07862416 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "potential" "-43.85791786 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "eeenergy" "-4.98351398 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "localecp" "-14.61422806 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "nonlocalecp" "1.29115107 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "flux" "-10.01746831 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "totenergy" "-21.64814406 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "kinetic" "21.77217213 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "potential" "-43.42031618 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "eeenergy" "-4.73027440 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "localecp" "-14.29275394 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "nonlocalecp" "1.15403904 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "flux" "-1.54466089 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "samples" "144 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "totenergy" "-21.45553363 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "kinetic" "20.81021279 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "potential" "-42.26574643 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "eeenergy" "-4.20979989 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "localecp" "-12.61049505 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "nonlocalecp" "0.10587678 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "flux" "-4.19781920 0.000001")
  else()
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "totenergy" "-21.77643336 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "kinetic" "22.08147768 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "potential" "-43.85791104 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "eeenergy" "-4.98351398 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "localecp" "-14.61422806 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "nonlocalecp" "1.29115788 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "flux" "-10.02287436 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS "samples" "144 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "totenergy" "-21.64720862 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "kinetic" "21.77346471 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "potential" "-43.42067333 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "eeenergy" "-4.73021029 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "localecp" "-14.29312925 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "nonlocalecp" "1.15399309 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "flux" "-1.54298684 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS "samples" "144.00000000 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "totenergy" "-21.45957106 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "kinetic" "20.80698636 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "potential" "-42.26655742 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "eeenergy" "-4.20985092 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "localecp" "-12.61110393 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "nonlocalecp" "0.10572588 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS "flux" "-4.18813112 0.00001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_mwalkers.in.xml
  THREADS 4
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS # DMC
)

  if(QMC_COMPLEX)
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "totenergy" "-21.68270259 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "kinetic" "21.11748654 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "potential" "-42.80018913 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "eeenergy" "-4.83342167 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "localecp" "-14.45356410 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "nonlocalecp" "2.03812375 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "flux" "-3.27806191 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "totenergy" "-21.69033565 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "kinetic" "19.35771944 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "potential" "-41.04805509 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "eeenergy" "-5.44399570 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "localecp" "-11.91329806 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "nonlocalecp" "1.86056579 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "flux" "-11.42913925 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "samples" "144 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "totenergy" "-21.68513132 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "kinetic" "18.13275914 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "potential" "-39.81789045 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "eeenergy" "-5.04401097 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "localecp" "-11.35350432 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "nonlocalecp" "2.13095195 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "flux" "-3.25659187 0.000001")
  else()
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "totenergy" "-21.68486281 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "kinetic" "21.11532515 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "potential" "-42.80018795 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "eeenergy" "-4.83342167 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "localecp" "-14.45356410 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "nonlocalecp" "2.03812493 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "flux" "-3.27346848 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS "samples" "144 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "totenergy" "-21.68976712 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "kinetic" "19.35818905 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "potential" "-41.04795617 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "eeenergy" "-5.44394275 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "localecp" "-11.91325982 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "nonlocalecp" "1.86057352 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "flux" "-11.43151415 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS "samples" "144.00000000 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "totenergy" "-21.68569623 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "kinetic" "18.13220853 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "potential" "-39.81790476 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "eeenergy" "-5.04410274 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "localecp" "-11.35334286 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "nonlocalecp" "2.13086795 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS "flux" "-3.26009227 0.00001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmcbatch_dmcbatch_mwalkers_serialized
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_mwalkers_serialized.in.xml
  THREADS 4
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS_SERIALIZED-r1-t4_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_dmcbatch_mwalkers.in.xml
  THREADS 4
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_jas-vmcbatch_dmcbatch_mwalkers_checks
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_dmcbatch_mwalkers_with_checks.in.xml
  THREADS 4
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t4_3_SCALARS # DMC
)

  if(QMC_COMPLEX)
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "totenergy" "-21.69126886 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "kinetic" "19.62048294 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "potential" "-41.31175180 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "eeenergy" "-5.78662718 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "localecp" "-12.25902950 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "nonlocalecp" "2.28523175 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "flux" "-2.60864883 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "totenergy" "-21.76410217 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "kinetic" "20.42744622 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "potential" "-42.19154839 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "eeenergy" "-5.74796574 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "localecp" "-12.53877422 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "nonlocalecp" "1.64651845 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "flux" "-6.56613667 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "samples" "144 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "totenergy" "-21.96273592 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "kinetic" "19.86537300 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "potential" "-41.82810772 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "eeenergy" "-5.92974620 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "localecp" "-12.66623722 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "nonlocalecp" "2.31920253 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "flux" "-5.04728191 0.000001")
  else()
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "totenergy" "-21.69343607 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "kinetic" "19.61830510 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "potential" "-41.31174117 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "eeenergy" "-5.78662718 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "localecp" "-12.25902950 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "nonlocalecp" "2.28524238 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "flux" "-2.60446436 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS "samples" "144.0000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "totenergy" "-21.76460322 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "kinetic" "20.42746547 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "potential" "-42.19206869 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "eeenergy" "-5.74793018 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "localecp" "-12.53946292 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "nonlocalecp" "1.64665128 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "flux" "-6.56446708 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS "samples" "144.00000000 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "totenergy" "-21.96271590 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "kinetic" "19.86641464 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "potential" "-41.82912952 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "eeenergy" "-5.92974087 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "localecp" "-12.66715852 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "nonlocalecp" "2.31906900 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS "flux" "-5.04892071 0.00001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_mwalkers.in.xml
  THREADS 16
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_dmcbatch_mwalkers.in.xml
  THREADS 16
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r1-t16_3_SCALARS # DMC
)

  if(QMC_COMPLEX)
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "totenergy" "-21.65227220 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "kinetic" "19.03441381 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "potential" "-40.68668601 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "eeenergy" "-5.28791536 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "localecp" "-11.38769047 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "nonlocalecp" "1.54024674 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "flux" "-10.19903930 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "totenergy" "-21.57222946 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "kinetic" "21.98319329 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "potential" "-43.55542275 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "eeenergy" "-4.55367707 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "localecp" "-14.68276787 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "nonlocalecp" "1.23234910 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "flux" "-7.10804334 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "samples" "144 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "totenergy" "-21.52125294 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "kinetic" "19.23591868 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "potential" "-40.75717161 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "eeenergy" "-5.38158923 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "localecp" "-11.78892084 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "nonlocalecp" "1.96466408 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "flux" "0.28123450 0.000001")
  else()
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "totenergy" "-21.65143365 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "kinetic" "19.03525227 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "potential" "-40.68668591 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "eeenergy" "-5.28791536 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "localecp" "-11.38769047 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "nonlocalecp" "1.54024683 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "flux" "-10.20067791 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "totenergy" "-21.56912218 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "kinetic" "21.98663172 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "potential" "-43.55575391 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "eeenergy" "-4.55372868 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "localecp" "-14.68286398 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "nonlocalecp" "1.23216566 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "flux" "-7.11570289 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS "samples" "144.00000000 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "totenergy" "-21.52069728 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "kinetic" "19.23677962 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "potential" "-40.75747690 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "eeenergy" "-5.38153225 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "localecp" "-11.78962654 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "nonlocalecp" "1.96500747 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS "flux" "0.28086537 0.00001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_mwalkers.in.xml
  PROCS 2
  THREADS 2
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_dmcbatch_mwalkers.in.xml
  PROCS 2
  THREADS 2
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t2_3_SCALARS # DMC
)

  if(QMC_COMPLEX)
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "totenergy" "-21.68065603 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "kinetic" "20.16256817 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "potential" "-41.84322421 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "eeenergy" "-4.90964385 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "localecp" "-13.25550100 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "nonlocalecp" "1.87324755 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "flux" "-8.99093561 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "totenergy" "-21.81768311 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "kinetic" "19.42117537 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "potential" "-41.23885848 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "eeenergy" "-5.43148508 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "localecp" "-11.91172090 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "nonlocalecp" "1.65567442 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "flux" "1.80616014 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "samples" "144.00000000 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "totenergy" "-21.89178478 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "kinetic" "18.94622059 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "potential" "-40.83800537 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "eeenergy" "-5.29808352 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "localecp" "-12.58587015 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "nonlocalecp" "2.59727523 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "flux" "-0.63238427 0.000001")
  else()
    # VMC without drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "totenergy" "-21.67955990 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "kinetic" "20.16365667 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "potential" "-41.84321657 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "eeenergy" "-4.90964385 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "localecp" "-13.25550100 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "nonlocalecp" "1.87325519 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "flux" "-8.99299657 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS "samples" "144.00000000 0.0")
    # VMC with drift
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "totenergy" "-21.81858401 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "kinetic" "19.42053111 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "potential" "-41.23911512 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "eeenergy" "-5.43133155 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "localecp" "-11.91199362 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "nonlocalecp" "1.65553696 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "flux" "1.81290367 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS "samples" "144.00000000 0.0")
    # DMC
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "totenergy" "-21.89306638 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "kinetic" "18.94520977 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "potential" "-40.83827614 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "eeenergy" "-5.29804535 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "localecp" "-12.58640579 0.000001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "nonlocalecp" "2.59750192 0.00001")
    list(APPEND DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS "flux" "-0.63118216 0.00001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_mwalkers.in.xml
  PROCS 2
  THREADS 3
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_inverter_host_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_mwalkers_inverter_host.in.xml
  PROCS 2
  THREADS 3
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_dmcbatch_mwalkers.in.xml
  PROCS 2
  THREADS 3
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS # DMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sdbatch_inverter_host_jas-vmcbatch_dmcbatch_mwalkers
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_sdbatch_vmcbatch_dmcbatch_mwalkers_inverter_host.in.xml
  PROCS 2
  THREADS 3
  SERIES 0 1 2
  SCALAR_VALUES
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_1_SCALARS # VMC without drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_2_SCALARS # VMC with drift
    DET_DIAMOND2_VMC_DMC_BATCH_MWALKERS-r2-t3_3_SCALARS # DMC
)

  if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "totenergy" "-21.09584624 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "kinetic" "15.78742199 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "potential" "-36.88326823 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "eeenergy" "-5.83551369 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "localecp" "-6.20246609 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "nonlocalecp" "0.70603624 0.000001")
  else()
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "totenergy" "-21.09320399 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "kinetic" "15.79004300 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "potential" "-36.88324699 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "eeenergy" "-5.83551803 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "ionion" "-25.55132719 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "localecp" "-6.20243325 0.000001")
    list(APPEND DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS "nonlocalecp" "0.70602897 0.000001")
  endif()

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_excited_pp-sd_jas-dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmcbatch_dmcbatch_excited.in.xml
  SERIES 1
  SCALAR_VALUES DET_DIAMOND2_DMC_BATCH_EXCITED_SCALARS # DMC
)

if(QMC_COMPLEX)
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "totenergy" "-20.47794518 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "kinetic" "13.73025788 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "potential" "-34.20820306 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "eeenergy" "-5.68986577 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "ionion" "-25.55132701 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "localecp" "-4.29351881 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "nonlocalecp" "1.32650852 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "samples" "150.00000000 0.0")
else()
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "totenergy" "-20.37647794 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "kinetic" "15.98381519 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "potential" "-36.36029312 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "eeenergy" "-5.68693002 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "ionion" "-25.55132701 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "localecp" "-5.36030900 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "nonlocalecp" "0.23827290 0.000001")
    list(APPEND DET_DIAMOND2_DMC_PW_SCALARS "samples" "150.00000000 0.0")
endif()

  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "totenergy" "-21.22700436 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "kinetic" "13.23665797 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "potential" "-34.46366233 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "eeenergy" "-5.97356744 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "ionion" "-25.55132719 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "localecp" "-3.40533497 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "nonlocalecp" "0.46656704 0.000001")
  list(APPEND DET_DIAMOND2_DMC_PW_BATCHED_SCALARS "samples" "143.99621209 0.000001")

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_pw_jas-dmc
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmc_dmc_pw.in.xml
  SERIES 1
  SCALAR_VALUES DET_DIAMOND2_DMC_PW_SCALARS # dMC
)

qmc_run_and_check(
  BASE_NAME deterministic-diamondC_2x1x1_pp-sd_pw_jas-dmcbatch
  BASE_DIR "${qmcpack_SOURCE_DIR}/tests/solids/diamondC_2x1x1_pp"
  INPUT_FILE det_qmc_vmc_dmc_pw_batched.in.xml
  SERIES 1
  SCALAR_VALUES DET_DIAMOND2_DMC_PW_BATCHED_SCALARS)

get_property(CURRENT_TESTS DIRECTORY PROPERTY TESTS)
add_labels_for_tests("${CURRENT_TESTS}")
