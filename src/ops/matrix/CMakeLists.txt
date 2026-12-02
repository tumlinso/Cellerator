get_filename_component(_ce_ops_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

# Independent host reference linked by tests and benchmarks.
add_library(cellerator_spmm_reference STATIC EXCLUDE_FROM_ALL
    spmm_reference.cc spmm_reference_operation.cc spmm_reference_signature.cc)
target_include_directories(cellerator_spmm_reference PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cellerator_spmm_reference PUBLIC Cellerator::headers)
target_compile_definitions(cellerator_spmm_reference PUBLIC
    CELLERATOR_ENABLE_CUDA=$<BOOL:${CELLERATOR_HAS_CUDA}>)
if(CELLERATOR_HAS_CUDA)
    target_link_libraries(cellerator_spmm_reference PUBLIC CUDA::cudart)
endif()

add_library(cellerator_op_matrix_patch STATIC patch.cc patch_provider.cc)
add_library(Cellerator::matrix_patch ALIAS cellerator_op_matrix_patch)
target_include_directories(cellerator_op_matrix_patch PUBLIC
    $<BUILD_INTERFACE:${_ce_ops_root}/include>
    $<INSTALL_INTERFACE:include>)
set_target_properties(cellerator_op_matrix_patch PROPERTIES EXPORT_NAME matrix_patch)
target_compile_features(cellerator_op_matrix_patch PUBLIC cxx_std_20)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cellerator_op_matrix_patch PRIVATE -fno-fast-math -ffp-contract=off)
endif()

add_library(cellerator_narrow_matmul STATIC narrow_matmul.cc)
add_library(Cellerator::narrow_matmul ALIAS cellerator_narrow_matmul)
target_include_directories(cellerator_narrow_matmul PUBLIC
    $<BUILD_INTERFACE:${_ce_ops_root}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(cellerator_narrow_matmul PUBLIC cxx_std_20)
target_compile_options(cellerator_narrow_matmul PRIVATE -fno-fast-math -ffp-contract=off)
set_target_properties(cellerator_narrow_matmul PROPERTIES EXPORT_NAME narrow_matmul)
install(TARGETS cellerator_narrow_matmul EXPORT CelleratorCoreTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(CELLERATOR_BUILD_TESTS)
    add_executable(cellerator_narrow_numeric_test
        ${CELLERATOR_CHECK_EXCLUDE_FROM_ALL} "${_ce_ops_root}/tests/math_reference/narrow_numeric_test.cc")
    target_link_libraries(cellerator_narrow_numeric_test PRIVATE Cellerator::narrow_matmul)
    add_test(NAME cellerator_narrow_numeric COMMAND cellerator_narrow_numeric_test)
endif()

if(CELLERATOR_HAS_CUDA)
    if(CUDAToolkit_VERSION VERSION_LESS 13
       AND CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)70(-real|-virtual)?(;|$)")
        add_library(cellerator_tiled_matmul_cuda STATIC
            tiled_matmul_cuda.cu
            panel_matmul_cuda.cu
            panel_projection_residual_cuda.cu
            indexed_tiled_matmul_cuda.cu
            tile_mix_cuda.cu
            tile_mix_worklist.cu
            tile_mix_backward.cu)
        add_library(Cellerator::tiled_matmul_cuda ALIAS cellerator_tiled_matmul_cuda)
        target_link_libraries(cellerator_tiled_matmul_cuda PUBLIC Cellerator::headers CUDA::cudart)
        set_target_properties(cellerator_tiled_matmul_cuda PROPERTIES
            EXPORT_NAME tiled_matmul_cuda CUDA_ARCHITECTURES 70-real
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
        install(TARGETS cellerator_tiled_matmul_cuda EXPORT CelleratorCoreTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

        add_executable(cellerator_panel_projection_test ${CELLERATOR_CHECK_EXCLUDE_FROM_ALL}
            "${_ce_ops_root}/tests/tensor_core/sm70/panel_projection_test.cu")
        target_link_libraries(cellerator_panel_projection_test PRIVATE
            Cellerator::tiled_matmul_cuda Cellerator::memory_cuda Cellerator::layout)
        set_target_properties(cellerator_panel_projection_test PROPERTIES
            CUDA_ARCHITECTURES 70-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
        add_test(NAME cellerator_panel_projection COMMAND cellerator_panel_projection_test)
        set_tests_properties(cellerator_panel_projection PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(cellerator_tile_mix_bench EXCLUDE_FROM_ALL
            "${_ce_ops_root}/bench/tensor_core/sm70/tile_mix_bench.cu")
        target_link_libraries(cellerator_tile_mix_bench PRIVATE Cellerator::tiled_matmul_cuda)
        set_target_properties(cellerator_tile_mix_bench PROPERTIES
            CUDA_ARCHITECTURES 70-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)

        if(CELLERATOR_BUILD_TESTS)
            add_executable(cellerator_tiled_matmul_volta_test
                "${_ce_ops_root}/tests/tensor_core/sm70/tiled_matmul_test.cu")
            target_link_libraries(cellerator_tiled_matmul_volta_test PRIVATE
                Cellerator::tiled_matmul_cuda Cellerator::memory_cuda)
            set_target_properties(cellerator_tiled_matmul_volta_test PROPERTIES
                CUDA_ARCHITECTURES 70-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
            add_test(NAME cellerator_tiled_matmul_volta COMMAND cellerator_tiled_matmul_volta_test)
            set_tests_properties(cellerator_tiled_matmul_volta PROPERTIES SKIP_RETURN_CODE 77)

            foreach(_direction IN ITEMS forward backward)
                set(_tile_mix_test "cellerator_tile_mix_${_direction}_volta")
                add_executable(${_tile_mix_test}_test
                    "${_ce_ops_root}/tests/tensor_core/sm70/tile_mix_${_direction}_test.cu")
                target_link_libraries(${_tile_mix_test}_test PRIVATE
                    Cellerator::tiled_matmul_cuda Cellerator::memory_cuda)
                set_target_properties(${_tile_mix_test}_test PROPERTIES
                    CUDA_ARCHITECTURES 70-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
                add_test(NAME ${_tile_mix_test} COMMAND ${_tile_mix_test}_test)
                set_tests_properties(${_tile_mix_test} PROPERTIES SKIP_RETURN_CODE 77)
            endforeach()
        endif()
    endif()

    add_library(cellerator_narrow_matmul_cuda STATIC narrow_matmul_cuda.cu)
    add_library(Cellerator::narrow_matmul_cuda ALIAS cellerator_narrow_matmul_cuda)
    target_link_libraries(cellerator_narrow_matmul_cuda PUBLIC
        Cellerator::narrow_matmul CUDA::cublasLt CUDA::cudart)
    set_target_properties(cellerator_narrow_matmul_cuda PROPERTIES
        EXPORT_NAME narrow_matmul_cuda CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    install(TARGETS cellerator_narrow_matmul_cuda EXPORT CelleratorCoreTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

    add_library(cellerator_csr_multiply STATIC csr_spmm.cu csr_spmv.cu csr_cusparse.cu)
    add_library(Cellerator::csr_multiply ALIAS cellerator_csr_multiply)
    target_include_directories(cellerator_csr_multiply
        PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        PRIVATE ${_ce_ops_root}/include)
    target_link_libraries(cellerator_csr_multiply PRIVATE CUDA::cudart CUDA::cusparse)
    set_target_properties(cellerator_csr_multiply PROPERTIES
        CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)

    add_library(cellerator_sliced_ell_multiply STATIC sparse/sliced_ell.cu)
    add_library(Cellerator::sliced_ell_multiply ALIAS cellerator_sliced_ell_multiply)
    target_link_libraries(cellerator_sliced_ell_multiply PUBLIC
        Cellerator::headers CUDA::cudart)
    set_target_properties(cellerator_sliced_ell_multiply PROPERTIES
        EXPORT_NAME sliced_ell_multiply POSITION_INDEPENDENT_CODE ON
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    install(TARGETS cellerator_sliced_ell_multiply EXPORT CelleratorCoreTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

    if(CELLERATOR_BUILD_TESTS)
        add_executable(cellerator_sliced_ell_test
            ${PROJECT_SOURCE_DIR}/tests/ops/matrix/sliced_ell_test.cu)
        target_link_libraries(cellerator_sliced_ell_test PRIVATE
            Cellerator::sliced_ell_multiply Cellerator::memory_cuda)
        set_target_properties(cellerator_sliced_ell_test PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
        add_test(NAME cellerator_sliced_ell COMMAND cellerator_sliced_ell_test)
        set_tests_properties(cellerator_sliced_ell PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
unset(_ce_ops_root)
