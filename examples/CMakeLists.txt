add_executable(saxpy saxpy.cpp)
target_link_libraries(saxpy PRIVATE broadside::broadside)

add_executable(c_dot c_dot.c)
target_link_libraries(c_dot PRIVATE broadside::broadside)
