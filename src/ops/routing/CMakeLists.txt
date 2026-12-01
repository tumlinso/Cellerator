add_library(cellerator_tile_routing STATIC tile_router.cc)
add_library(Cellerator::tile_routing ALIAS cellerator_tile_routing)
target_link_libraries(cellerator_tile_routing PUBLIC Cellerator::headers)
target_compile_options(cellerator_tile_routing PRIVATE -fno-fast-math -ffp-contract=off)
set_target_properties(cellerator_tile_routing PROPERTIES EXPORT_NAME tile_routing)
install(TARGETS cellerator_tile_routing EXPORT CelleratorCoreTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TARGET Cellerator::tiled_matmul_cuda)
    add_library(cellerator_tile_routing_cuda STATIC tile_router_cuda.cu)
    add_library(Cellerator::tile_routing_cuda ALIAS cellerator_tile_routing_cuda)
    target_link_libraries(cellerator_tile_routing_cuda PUBLIC
        Cellerator::tile_routing Cellerator::tiled_matmul_cuda)
    set_target_properties(cellerator_tile_routing_cuda PROPERTIES
        EXPORT_NAME tile_routing_cuda CUDA_ARCHITECTURES 70-real
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    install(TARGETS cellerator_tile_routing_cuda EXPORT CelleratorCoreTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

    if(CELLERATOR_BUILD_TESTS)
        add_executable(cellerator_predictive_tile_routing_volta_test
            "${PROJECT_SOURCE_DIR}/tests/tensor_core/sm70/predictive_tile_routing_test.cu")
        target_link_libraries(cellerator_predictive_tile_routing_volta_test PRIVATE
            Cellerator::tile_routing_cuda Cellerator::memory_cuda Cellerator::predictive_tile_packing)
        set_target_properties(cellerator_predictive_tile_routing_volta_test PROPERTIES
            CUDA_ARCHITECTURES 70-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
        add_test(NAME cellerator_predictive_tile_routing_volta
            COMMAND cellerator_predictive_tile_routing_volta_test)
        set_tests_properties(cellerator_predictive_tile_routing_volta PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
