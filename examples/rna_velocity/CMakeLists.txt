add_executable(ceNativeNeighborhoodMoments "${CMAKE_CURRENT_LIST_DIR}/main.cc")
target_compile_features(ceNativeNeighborhoodMoments PRIVATE cxx_std_20)
target_link_libraries(ceNativeNeighborhoodMoments PRIVATE
    Cellerator::prepared_relation_cuda Cellerator::native_numeric)
set_target_properties(ceNativeNeighborhoodMoments PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
