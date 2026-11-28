# VkBakerLib (hlradc::baker): the baker, headless Vulkan compute (baker::VkBaker)
# (Tier 3): direct lighting, the shadow anti-aliasing, the surface radiance cascades and the fit's
# sample evaluation. GLSL compute shaders are compiled to SPIR-V at build time and embedded in headers.
# Depends on SceneLib, CascadeLib, BvhLib and ParallelLib, never on BspLib (the tier lint
# checks every include, transitively).
#
# Needs a GLSL compiler (glslangValidator, or glslc) and the Vulkan headers and loader: hlradc has one baker, so
# a tree without them does not configure (milestone 37 step 1.1).
if(NOT HLRADC_GLSL_COMPILER)
    message(FATAL_ERROR "hlradc needs a GLSL compiler to build its compute shaders: install glslangValidator "
                        "(LunarG Vulkan SDK with VULKAN_SDK set on Windows, or glslang / glslang-tools / shaderc on Linux)")
endif()
message(STATUS "VkBakerLib: compiling shaders with ${HLRADC_GLSL_COMPILER} (${HLRADC_GLSL_COMPILER_KIND})")

find_package(Vulkan)
if(NOT Vulkan_FOUND)
    message(FATAL_ERROR "hlradc needs the Vulkan headers and loader: install the LunarG Vulkan SDK "
                        "(set VULKAN_SDK on Windows, or install vulkan-headers + vulkan-loader-devel / libvulkan-dev on Linux)")
endif()
message(STATUS "VkBakerLib: Vulkan ${Vulkan_VERSION} (${Vulkan_LIBRARY})")

add_library(VkBakerLib STATIC
    src/ShaderRegistry.cpp
    src/VulkanContext.cpp
    src/VulkanResources.cpp
    src/Submission.cpp
    src/Transfer.cpp
    src/BvhTracer.cpp
    src/CascadeResources.cpp
    src/RecordCacheSelection.cpp
    src/CascadeTracer.cpp
    src/KernelPipelines.cpp
    src/CommandRecording.cpp
    src/BackgroundSubmissions.cpp
    src/DirectPass.cpp
    src/ShadowAaFolds.cpp
    src/ShadowAaPass.cpp
    src/AoPass.cpp
    src/FitSamples.cpp
    src/ReconstructionPass.cpp
    src/BakeResources.cpp
    src/VkBaker.cpp
    src/VkBakerLight.cpp
    src/RecordPass.cpp
    src/VkBakerLightBatch.cpp
    src/LightSteps.cpp
    src/VkBakerStyles.cpp)
add_library(hlradc::VkBakerLib ALIAS VkBakerLib)
target_include_directories(VkBakerLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(VkBakerLib
    PUBLIC  hlradc::SceneLib hlradc::CascadeLib hlradc::BvhLib hlradc::MathLib hlradc::ParallelLib Vulkan::Vulkan
    PRIVATE hlradc_warnings)
target_compile_definitions(VkBakerLib PRIVATE
    HLRADC_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    HLRADC_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    HLRADC_VERSION_PATCH=${PROJECT_VERSION_PATCH})

hlradc_embed_shaders(VkBakerLib
    SOURCES      shaders/bvh_layout_probe.comp
                 shaders/scene_layout_probe.comp
                 shaders/shared_constants_probe.comp
                 shaders/bvh_traverse_test.comp
                 shaders/direct_lighting.comp
                 shaders/shadow_kinks.comp
                 shaders/shadow_aa.comp
                 shaders/cascade.comp
                 shaders/compose.comp
                 shaders/style_interleave.comp
                 shaders/dense_gather.comp
                 shaders/luxel_dilate.comp
                 shaders/footprint_mean.comp
                 shaders/edge_consensus.comp
                 shaders/ao_near.comp
                 shaders/ao_gather.comp
                 shaders/ao_dirt.comp
                 shaders/ao_compose.comp
    INCLUDE_DIRS shaders/include
    NAMESPACE    hlradc::baker::shaders
    TARGET_ENV   vulkan1.1)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
