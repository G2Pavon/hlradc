# ParallelLib (hlradc::parallel): the process's persistent thread pool and the deterministic
# parallel loop (parallel_for, parallel_ranges, BackgroundWork) used by scene building, the cascade
# layout, the fit and the baker's host work. Tier 2 (threads, no file I/O); no project dependency.
add_library(ParallelLib STATIC
    src/ParallelFor.cpp)
add_library(hlradc::ParallelLib ALIAS ParallelLib)
target_include_directories(ParallelLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ParallelLib
    PRIVATE hlradc_warnings)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
