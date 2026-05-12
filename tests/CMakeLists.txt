include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
    URL_HASH SHA256=8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Convenience: build helper that wires in broadside + gtest.
function(broadside_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE
        broadside::broadside
        GTest::gtest_main)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

broadside_add_test(test_arch         test_arch.cpp)
broadside_add_test(test_construct    test_construct.cpp)
broadside_add_test(test_arithmetic   test_arithmetic.cpp)
broadside_add_test(test_bitwise      test_bitwise.cpp)
broadside_add_test(test_compare      test_compare.cpp)
broadside_add_test(test_memory       test_memory.cpp)
broadside_add_test(test_reductions   test_reductions.cpp)
broadside_add_test(test_c_api        test_c_api.cpp)
