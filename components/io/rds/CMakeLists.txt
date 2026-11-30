add_executable(cellerator_rds_access_bench EXCLUDE_FROM_ALL bench/access_bench.cc)
target_link_libraries(cellerator_rds_access_bench PRIVATE Cellerator::io Threads::Threads)
set_target_properties(cellerator_rds_access_bench PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

if(CELLERATOR_BUILD_TESTS)
    add_executable(cellerator_rds_indexed_test tests/indexed_read.cc)
    target_link_libraries(cellerator_rds_indexed_test PRIVATE
        Cellerator::io Cellerator::execution_streaming Threads::Threads)
    set_target_properties(cellerator_rds_indexed_test PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

    find_program(CELLERATOR_RSCRIPT NAMES Rscript)
    if(CELLERATOR_RSCRIPT)
        execute_process(COMMAND "${CELLERATOR_RSCRIPT}" --vanilla -e
            "quit(status=if(requireNamespace('Matrix', quietly=TRUE)) 0 else 1)"
            RESULT_VARIABLE _rds_fixture_available OUTPUT_QUIET ERROR_QUIET)
        if(_rds_fixture_available EQUAL 0)
            set(_rds_fixture "${CMAKE_CURRENT_BINARY_DIR}/rds-fixture.rds")
            set(CELLERATOR_RDS_TEST_FIXTURE "${_rds_fixture}" PARENT_SCOPE)
            add_test(NAME cellerator-rds-fixture COMMAND "${CELLERATOR_RSCRIPT}" --vanilla
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_fixture.R" "${_rds_fixture}")
            set_tests_properties(cellerator-rds-fixture PROPERTIES FIXTURES_SETUP rds-fixture)
            add_test(NAME cellerator-rds-indexed COMMAND cellerator_rds_indexed_test "${_rds_fixture}")
            set_tests_properties(cellerator-rds-indexed PROPERTIES FIXTURES_REQUIRED rds-fixture)
        endif()
    endif()
endif()
