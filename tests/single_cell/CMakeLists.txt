set(CMAKE_CXX_SCAN_FOR_MODULES ON)
add_executable(cellerator_single_cell_methods_test methods.cpp)
target_link_libraries(cellerator_single_cell_methods_test PRIVATE
    Cellerator::cpu_numerics cellerator_velocity_reference)
add_test(NAME cellerator-single-cell-methods COMMAND cellerator_single_cell_methods_test)

if(TARGET Cellerator::io AND CELLERATOR_IO_ENABLE_ANNDATA AND (ANNDATAPP_ENABLE_HDF5 OR ANNDATAPP_ENABLE_ZARR))
    add_executable(cellerator_single_cell_anndata_test anndata_modeling.cpp)
    target_include_directories(cellerator_single_cell_anndata_test PRIVATE
        "${PROJECT_SOURCE_DIR}/examples/preprocessing/examples")
    target_link_libraries(cellerator_single_cell_anndata_test PRIVATE
        Cellerator::io cellerator_preprocessing_reference cellerator_velocity_reference)
    add_test(NAME cellerator-single-cell-anndata COMMAND cellerator_single_cell_anndata_test)
endif()
