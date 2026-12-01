set(CMAKE_CXX_SCAN_FOR_MODULES ON)

if(CELLERATOR_ENABLE_IO_PYTHON AND CELLERATOR_ENABLE_PREPROCESS)
  add_library(cellerator_backed_preprocess STATIC)
  add_library(Cellerator::preprocess ALIAS cellerator_backed_preprocess)
  set_target_properties(cellerator_backed_preprocess PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_compile_features(cellerator_backed_preprocess PUBLIC cxx_std_20)
  target_sources(cellerator_backed_preprocess PUBLIC FILE_SET CXX_MODULES
    BASE_DIRS src FILES src/backed_matrix_bridge.cppm)
  target_link_libraries(cellerator_backed_preprocess PUBLIC Cellerator::cpu_numerics)
endif()

if(NOT CELLERATOR_BUILD_PREPROCESS_EXAMPLES)
  return()
endif()

add_library(cellerator_preprocessing_reference STATIC)
set_target_properties(cellerator_preprocessing_reference PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(cellerator_preprocessing_reference PUBLIC cxx_std_20)
target_sources(cellerator_preprocessing_reference
  PUBLIC FILE_SET CXX_MODULES BASE_DIRS src
    FILES src/cellerator.example.preprocessing.cppm src/qc.cppm src/hvg.cppm
  PRIVATE src/preprocess.cpp src/qc.cpp src/hvg.cpp)
target_link_libraries(cellerator_preprocessing_reference PUBLIC Cellerator::cpu_numerics)
target_compile_options(cellerator_preprocessing_reference PRIVATE -Wall -Wextra -Wpedantic)
if(CELLERATOR_ENABLE_METHOD_SANITIZERS)
  target_compile_options(cellerator_preprocessing_reference PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(cellerator_preprocessing_reference PUBLIC -fsanitize=address,undefined)
endif()

add_executable(cellerator_preprocess_example examples/basic.cpp)
target_link_libraries(cellerator_preprocess_example PRIVATE cellerator_preprocessing_reference)
add_executable(cellerator_preprocess_modeling_example examples/modeling.cpp)
target_link_libraries(cellerator_preprocess_modeling_example PRIVATE cellerator_preprocessing_reference)

if(CELLERATOR_BUILD_TESTS)
  foreach(suite IN ITEMS numerics hvg dispatch transform)
    add_executable(cellerator_preprocess_${suite} tests/test_${suite}.cpp)
    target_link_libraries(cellerator_preprocess_${suite} PRIVATE cellerator_preprocessing_reference)
    add_test(NAME cellerator-preprocess-${suite} COMMAND cellerator_preprocess_${suite})
  endforeach()
  add_executable(cellerator_preprocess_zeroalloc tests/test_zeroalloc.cpp)
  target_link_libraries(cellerator_preprocess_zeroalloc PRIVATE cellerator_preprocessing_reference)
  if(CELLERATOR_ENABLE_METHOD_SANITIZERS)
    add_test(NAME cellerator-preprocess-sanitized-behavior COMMAND cellerator_preprocess_zeroalloc)
    set_tests_properties(cellerator-preprocess-sanitized-behavior PROPERTIES SKIP_RETURN_CODE 77)
  else()
    add_test(NAME cellerator-preprocess-zeroalloc COMMAND cellerator_preprocess_zeroalloc)
    set_tests_properties(cellerator-preprocess-zeroalloc PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  add_test(NAME cellerator-preprocess-example COMMAND cellerator_preprocess_example)
  add_test(NAME cellerator-preprocess-modeling COMMAND cellerator_preprocess_modeling_example)
endif()

if(CELLERATOR_BUILD_METHOD_QUALIFICATION)
  if(TARGET anndatapp::anndatapp)
    add_executable(cellerator_preprocess_interop_driver tests/interop_driver.cpp)
    target_link_libraries(cellerator_preprocess_interop_driver PRIVATE cellerator_preprocessing_reference anndatapp::anndatapp)
  endif()
  add_executable(cellerator_preprocess_benchmark "${PROJECT_SOURCE_DIR}/bench/preprocessing/qualification.cpp")
  target_link_libraries(cellerator_preprocess_benchmark PRIVATE cellerator_preprocessing_reference)
endif()
