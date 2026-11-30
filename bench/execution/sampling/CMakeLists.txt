if(TARGET Cellerator::io AND CELLERATOR_IO_ENABLE_RDS)
    add_executable(cellerator_atlas_rare_adaptive EXCLUDE_FROM_ALL
        rare_adaptive.cc rds_panel.cc)
    target_link_libraries(cellerator_atlas_rare_adaptive PRIVATE Cellerator::io)
    set_target_properties(cellerator_atlas_rare_adaptive PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

    add_executable(cellerator_atlas_online EXCLUDE_FROM_ALL
        online_evidence.cc rds_panel.cc
        "${PROJECT_SOURCE_DIR}/src/execution/tuning/progressive_blocks.cc")
    target_include_directories(cellerator_atlas_online PRIVATE "${PROJECT_SOURCE_DIR}/src/execution/tuning")
    target_link_libraries(cellerator_atlas_online PRIVATE Cellerator::io)
    set_target_properties(cellerator_atlas_online PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

    add_executable(cellerator_atlas_randomization_reference EXCLUDE_FROM_ALL
        randomization_reference.cc rds_panel.cc
        "${PROJECT_SOURCE_DIR}/src/execution/tuning/progressive_blocks.cc")
    target_include_directories(cellerator_atlas_randomization_reference PRIVATE "${PROJECT_SOURCE_DIR}/src/execution/tuning")
    target_link_libraries(cellerator_atlas_randomization_reference PRIVATE Cellerator::io)
    set_target_properties(cellerator_atlas_randomization_reference PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

    add_executable(cellerator_atlas_refine EXCLUDE_FROM_ALL
        refine_bounds.cc panel_bounds.cc rds_panel.cc)
    target_link_libraries(cellerator_atlas_refine PRIVATE Cellerator::io)
    set_target_properties(cellerator_atlas_refine PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

    add_executable(cellerator_atlas_fresh_check EXCLUDE_FROM_ALL fresh_check.cc rds_panel.cc)
    target_link_libraries(cellerator_atlas_fresh_check PRIVATE Cellerator::io)
    set_target_properties(cellerator_atlas_fresh_check PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)

    add_executable(cellerator_atlas_sampling EXCLUDE_FROM_ALL
        atlas_sampling.cc rds_panel.cc
        "${PROJECT_SOURCE_DIR}/src/execution/tuning/progressive_blocks.cc")
    target_include_directories(cellerator_atlas_sampling PRIVATE
        "${PROJECT_SOURCE_DIR}/src/execution/tuning")
    target_link_libraries(cellerator_atlas_sampling PRIVATE Cellerator::io)
    set_target_properties(cellerator_atlas_sampling PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
    if(NOT CELLERATOR_ENABLE_CUDA STREQUAL "OFF")
        target_sources(cellerator_atlas_sampling PRIVATE cuda_fold.cu)
        target_compile_definitions(cellerator_atlas_sampling PRIVATE ATLAS_SAMPLING_CUDA)
    endif()
endif()
