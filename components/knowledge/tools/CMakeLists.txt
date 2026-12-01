find_package(PkgConfig REQUIRED)
pkg_check_modules(CELLERATOR_KNOWLEDGE_CURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(CELLERATOR_KNOWLEDGE_JANSSON_ROOT "" CACHE PATH "Jansson installation prefix for the knowledge tool")
if(NOT CELLERATOR_KNOWLEDGE_JANSSON_ROOT)
    pkg_check_modules(CELLERATOR_KNOWLEDGE_JANSSON QUIET jansson>=2.14)
endif()
find_path(CELLERATOR_KNOWLEDGE_JANSSON_INCLUDE jansson.h
    HINTS ${CELLERATOR_KNOWLEDGE_JANSSON_INCLUDE_DIRS} "${CELLERATOR_KNOWLEDGE_JANSSON_ROOT}"
    PATHS "${JANSSON_ROOT}" "$ENV{JANSSON_ROOT}" "$ENV{CONDA_PREFIX}" PATH_SUFFIXES include)
find_library(CELLERATOR_KNOWLEDGE_JANSSON_LIBRARY NAMES jansson libjansson.so.4 NAMES_PER_DIR
    HINTS ${CELLERATOR_KNOWLEDGE_JANSSON_LIBRARY_DIRS} "${CELLERATOR_KNOWLEDGE_JANSSON_ROOT}"
    PATHS "${JANSSON_ROOT}" "$ENV{JANSSON_ROOT}" "$ENV{CONDA_PREFIX}" PATH_SUFFIXES lib)
if(NOT CELLERATOR_KNOWLEDGE_JANSSON_INCLUDE OR NOT CELLERATOR_KNOWLEDGE_JANSSON_LIBRARY)
    message(FATAL_ERROR "The knowledge tool needs the Jansson C development library. Set CELLERATOR_KNOWLEDGE_JANSSON_ROOT to its installation prefix.")
endif()

add_executable(cellerator-knowledge main.cc snapshot.cc compile.cc)
target_compile_features(cellerator-knowledge PRIVATE cxx_std_20)
set_target_properties(cellerator-knowledge PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(cellerator-knowledge PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include" "${CELLERATOR_KNOWLEDGE_JANSSON_INCLUDE}")
target_link_libraries(cellerator-knowledge PRIVATE
    PkgConfig::CELLERATOR_KNOWLEDGE_CURL OpenSSL::Crypto "${CELLERATOR_KNOWLEDGE_JANSSON_LIBRARY}")
install(TARGETS cellerator-knowledge RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
