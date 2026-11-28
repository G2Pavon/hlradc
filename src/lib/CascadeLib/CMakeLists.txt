# CascadeLib (hlradc::cascade): CPU side of the surface Radiance Cascades
# (milestone 7): parameters, hemisphere direction tables, the probe
# hierarchy built over a BakeScene's lightmap charts, and a CPU twin of the cascade
# used as the CPU twin of the GPU kernels. Flat data, pure functions, no Vulkan.
# Depends on MathLib, BvhLib, SceneLib and ParallelLib.
add_library(CascadeLib STATIC
    src/CascadeLayout.cpp
    src/Directions.cpp
    src/GpuCascadePacking.cpp
    src/CascadeTwin.cpp
    src/ShadingRecord.cpp
    src/AoTwins.cpp)
add_library(hlradc::CascadeLib ALIAS CascadeLib)
target_include_directories(CascadeLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(CascadeLib
    PUBLIC  hlradc::MathLib hlradc::BvhLib hlradc::SceneLib hlradc::ParallelLib
    PRIVATE hlradc_warnings)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
