# LightingLib (hlradc::lighting): the run's stages above the Vulkan baker, which src/app/main.cpp composes (milestone 41):
# the bake with the fit beside it (lighting/BakeAndFit.h) and the CLI's settings (lighting/Presets.h; milestone 20). The
# map's file is read and written by src/app/main.cpp with bsp:: and scene:: (milestone 43). Tier 3, above the baker.
add_library(LightingLib STATIC
    src/BakeAndFit.cpp)
add_library(hlradc::LightingLib ALIAS LightingLib)
target_include_directories(LightingLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(LightingLib
    PUBLIC  hlradc::VkBakerLib hlradc::SceneLib hlradc::CascadeLib hlradc::BspLib
    PRIVATE hlradc_warnings)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
