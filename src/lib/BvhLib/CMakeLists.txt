# BvhLib (hlradc::bvh): CPU-side binned-SAH BVH builder, flat GPU node/
# triangle packing and a CPU reference traversal. Pure data-oriented kernels
# over contiguous buffers; no Vulkan. Depends strictly on MathLib.
add_library(BvhLib STATIC
    src/BvhBuilder.cpp
    src/BvhTraversal.cpp
    src/WideBvh.cpp)
add_library(hlradc::BvhLib ALIAS BvhLib)
target_include_directories(BvhLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(BvhLib
    PUBLIC  hlradc::MathLib
    PRIVATE hlradc_warnings)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
