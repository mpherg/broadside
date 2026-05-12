cmake_minimum_required(VERSION 3.20)
project(broadside
    VERSION 0.1.0
    DESCRIPTION "Portable C++20 SIMD abstraction with C bindings"
    LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BROADSIDE_BUILD_TESTS    "Build broadside unit tests"        ON)
option(BROADSIDE_BUILD_EXAMPLES "Build broadside example programs"  ON)
option(BROADSIDE_NATIVE         "Compile with -march=native"        ON)

# -----------------------------------------------------------------------------
# Header-only C++ interface target
# -----------------------------------------------------------------------------
add_library(broadside_headers INTERFACE)
add_library(broadside::headers ALIAS broadside_headers)

target_include_directories(broadside_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

target_compile_features(broadside_headers INTERFACE cxx_std_20)

# -----------------------------------------------------------------------------
# Compiled library exposing the C ABI
# -----------------------------------------------------------------------------
add_library(broadside
    src/c_api.cpp)
add_library(broadside::broadside ALIAS broadside)

target_link_libraries(broadside PUBLIC broadside_headers)
set_target_properties(broadside PROPERTIES
    VERSION   ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON)

if(BROADSIDE_NATIVE AND NOT MSVC)
    target_compile_options(broadside_headers INTERFACE -march=native)
endif()

if(MSVC)
    target_compile_options(broadside_headers INTERFACE /W4 /permissive-)
else()
    target_compile_options(broadside_headers INTERFACE
        -Wall -Wextra -Wpedantic -Wno-unused-function)
endif()

# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
if(BROADSIDE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(BROADSIDE_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# -----------------------------------------------------------------------------
# Install
# -----------------------------------------------------------------------------
include(GNUInstallDirs)
install(DIRECTORY include/broadside DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS broadside broadside_headers
        EXPORT  broadsideTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
