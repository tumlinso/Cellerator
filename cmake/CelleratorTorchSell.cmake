include(GNUInstallDirs)

if(NOT CELLERATOR_ENABLE_TORCH_SELL AND NOT CELLERATOR_ENABLE_TORCH_SELL_PYTHON)
    return()
endif()
if(NOT TARGET Cellerator::execution_streaming_cuda)
    message(FATAL_ERROR "The SELL Torch adapter requires the Cellerator CUDA backend.")
endif()

include("${PROJECT_SOURCE_DIR}/cmake/CelleratorTorchDependency.cmake")
if(NOT TARGET c10_cuda)
    message(FATAL_ERROR "The SELL Torch adapter requires a CUDA-enabled Torch installation.")
endif()
find_package(Threads REQUIRED)

add_library(cellerator_torch_sell STATIC
    "${PROJECT_SOURCE_DIR}/src/interop/torch/sell.cc"
    "${PROJECT_SOURCE_DIR}/src/interop/torch/sell_packet.cc"
    "${PROJECT_SOURCE_DIR}/src/interop/torch/sell_packet_cuda.cu"
    "${PROJECT_SOURCE_DIR}/src/interop/torch/batches.cc"
    "${PROJECT_SOURCE_DIR}/src/interop/torch/planned_batches.cc")
add_library(Cellerator::torch_sell ALIAS cellerator_torch_sell)
set_target_properties(cellerator_torch_sell PROPERTIES
    EXPORT_NAME torch_sell POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
target_compile_features(cellerator_torch_sell PUBLIC cxx_std_20)
target_link_libraries(cellerator_torch_sell PUBLIC
    Cellerator::sliced_ell_multiply
    Cellerator::execution_streaming_cuda
    ${CELLERATOR_TORCH_LINK_TARGETS}
    c10_cuda
    PRIVATE Threads::Threads)
target_compile_options(cellerator_torch_sell PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:${CELLERATOR_TORCH_CXX_OPTIONS}>")

install(TARGETS cellerator_torch_sell EXPORT CelleratorTorchSellTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT TorchSell)
install(EXPORT CelleratorTorchSellTargets NAMESPACE Cellerator::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator" COMPONENT TorchSell)

function(cellerator_append_torch_sell_package_config)
    file(APPEND "${CELLERATOR_HOST_CONFIG}" [=[
if("torch_sell" IN_LIST Cellerator_FIND_COMPONENTS)
    include(CMakeFindDependencyMacro)
    find_dependency(Torch)
    find_dependency(Threads)
    include("${CMAKE_CURRENT_LIST_DIR}/CelleratorTorchSellTargets.cmake")
    set(Cellerator_torch_sell_FOUND TRUE)
endif()
]=])
endfunction()

add_executable(cellerator_sell_direct_bench ${CELLERATOR_CHECK_EXCLUDE_FROM_ALL}
    "${PROJECT_SOURCE_DIR}/bench/torch_sell/direct_mm.cc")
target_link_libraries(cellerator_sell_direct_bench PRIVATE
    Cellerator::torch_sell)

if(CELLERATOR_BUILD_TESTS)
    target_compile_definitions(cellerator_torch_sell PRIVATE CELLERATOR_TORCH_SELL_TEST_HOOKS)
    add_executable(cellerator_torch_sell_test
        "${PROJECT_SOURCE_DIR}/tests/interop/torch_sell_test.cc")
    target_compile_definitions(cellerator_torch_sell_test PRIVATE CELLERATOR_TORCH_SELL_TEST_HOOKS)
    target_link_libraries(cellerator_torch_sell_test PRIVATE Cellerator::torch_sell)
    add_test(NAME cellerator_torch_sell COMMAND cellerator_torch_sell_test)
    add_test(NAME cellerator_torch_sell_cuda COMMAND cellerator_torch_sell_test --cuda)
    set_tests_properties(cellerator_torch_sell_cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(CELLERATOR_ENABLE_TORCH_SELL_PYTHON)
    if(NOT cellerator_torch_python_prefix)
        message(FATAL_ERROR "The selected Python interpreter must provide Torch.")
    endif()
    add_subdirectory("${PROJECT_SOURCE_DIR}/python/bindings/torch_sell"
        "${PROJECT_BINARY_DIR}/python/bindings/torch_sell")
endif()
