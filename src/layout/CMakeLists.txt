get_filename_component(_ce_layout_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_library(cellerator_layout STATIC
    factorized_interaction.cc
    projection/feature_major_tiles.cc
    projection/panel_projection.cc
    projection/mma_hybrid.cc
    projection/mma_hybrid_builder.cc
    sliced_ell_partition.cc
    mma_physical_cover_validation.cc)
add_library(Cellerator::layout ALIAS cellerator_layout)
target_include_directories(cellerator_layout PUBLIC
    $<BUILD_INTERFACE:${_ce_layout_root}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(cellerator_layout PUBLIC cxx_std_20)
if(TARGET Cellerator::support)
    target_link_libraries(cellerator_layout PUBLIC Cellerator::support)
endif()
set_target_properties(cellerator_layout PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CELLERATOR_BUILD_TESTS)
    add_executable(cellerator_sliced_ell_partition_test
        ${_ce_layout_root}/tests/layout/sliced_ell_partition_test.cc)
    target_link_libraries(cellerator_sliced_ell_partition_test PRIVATE Cellerator::layout)
    target_compile_definitions(cellerator_sliced_ell_partition_test PRIVATE CELLERATOR_ENABLE_CUDA=0)
    add_test(NAME cellerator_sliced_ell_partition COMMAND cellerator_sliced_ell_partition_test)
endif()
add_subdirectory(projection)
unset(_ce_layout_root)
