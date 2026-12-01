add_library(cellerator_predictive_tile_packing STATIC
    predictive_tiles.cc tile_route_probes.cc tile_member_proposals.cc tile_packing_replay.cc)
add_library(Cellerator::predictive_tile_packing ALIAS cellerator_predictive_tile_packing)
target_link_libraries(cellerator_predictive_tile_packing PUBLIC Cellerator::tile_routing)
target_compile_options(cellerator_predictive_tile_packing PRIVATE -fno-fast-math -ffp-contract=off)
set_target_properties(cellerator_predictive_tile_packing PROPERTIES EXPORT_NAME predictive_tile_packing)
install(TARGETS cellerator_predictive_tile_packing EXPORT CelleratorCoreTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(CELLERATOR_BUILD_TESTS)
    foreach(_case IN ITEMS predictive_tile_packing tile_member_proposals tile_route_probes tile_packing_replay)
        add_executable(cellerator_${_case}_test "${PROJECT_SOURCE_DIR}/tests/geometry/${_case}_test.cc")
        target_link_libraries(cellerator_${_case}_test PRIVATE Cellerator::predictive_tile_packing)
        add_test(NAME cellerator_${_case} COMMAND cellerator_${_case}_test)
    endforeach()
endif()
