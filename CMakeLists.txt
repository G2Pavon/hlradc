cmake_minimum_required(VERSION 3.25)

project(hlradc
    VERSION 0.1.0
    DESCRIPTION "Offline lightmap baker for GoldSrc BSP v30 using surface Radiance Cascades on Vulkan compute"
    LANGUAGES CXX)

set(HLRADC_VERSION_SUFFIX "-alpha" CACHE STRING "Pre-release suffix appended to the displayed version (empty for final releases)")
set(HLRADC_VERSION_STRING "${PROJECT_VERSION}${HLRADC_VERSION_SUFFIX}")

# ---------------------------------------------------------------------------
# Language standard: C++23, no compiler extensions
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

# The tests, the lints and their fixture maps (test/, src/app/test/, src/lib/*/test/, tools/, maps/) exist in the development
# tree only; the public source export leaves them out, so there the tests default OFF
# and the build needs neither Catch2 nor Python.
if(EXISTS "${PROJECT_SOURCE_DIR}/test/HlradcTesting.cmake" AND EXISTS "${PROJECT_SOURCE_DIR}/tools/lint/tiers.py"
   AND EXISTS "${PROJECT_SOURCE_DIR}/maps/dev.bsp")
    set(hlradc_development_tree ON)
else()
    set(hlradc_development_tree OFF)
endif()
option(HLRADC_BUILD_TESTS "Build the Catch2 unit test suites (development tree only)" ${hlradc_development_tree})
if(HLRADC_BUILD_TESTS AND NOT hlradc_development_tree)
    message(FATAL_ERROR "HLRADC_BUILD_TESTS needs the development tree (test/, src/lib/*/test/, tools/, maps/), which this "
                        "source tree does not have: configure with -DHLRADC_BUILD_TESTS=OFF")
endif()
option(HLRADC_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

# Sanitizers for every target (third parties included): "address,undefined" or "thread"; errors are not
# recoverable, so a finding fails its test. Example: cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo
# -DHLRADC_SANITIZE=address,undefined
set(HLRADC_SANITIZE "" CACHE STRING "Sanitizers for every target: address,undefined or thread (empty: none)")
if(HLRADC_SANITIZE)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        if(HLRADC_SANITIZE STREQUAL "address")
            add_compile_options(/fsanitize=address)
        else()
            message(FATAL_ERROR "HLRADC_SANITIZE='${HLRADC_SANITIZE}' is not supported under the MSVC frontend (only 'address')")
        endif()
    else()
        add_compile_options(-fsanitize=${HLRADC_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
        add_link_options(-fsanitize=${HLRADC_SANITIZE})
    endif()
endif()

# x86-64-v3 (AVX2, FMA, BMI2) for every target, OFF by default (milestone 32 step 1.7, decision Q7): the default build
# stays portable x86-64 and every baseline digest is recorded with it. -ffp-contract=off keeps a multiply and an add
# two roundings where FMA would fuse them (GCC's default in ISO mode, not Clang's), so the arithmetic is the portable
# build's; milestone 32 (section 6.2) measured identical bytes on two maps, -1.5 % of wall clock
# and -4.5 % of CPU. A binary built with it does not start on a CPU without AVX2. Verify the whole byte baseline
# under it before relying on it.
option(HLRADC_X86_64_V3 "Build for x86-64-v3 (AVX2) with -ffp-contract=off; the binary needs an AVX2 CPU" OFF)
if(HLRADC_X86_64_V3)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        message(FATAL_ERROR "HLRADC_X86_64_V3 needs GCC or Clang on x86-64 (found ${CMAKE_CXX_COMPILER_ID} on ${CMAKE_SYSTEM_PROCESSOR})")
    endif()
    add_compile_options(-march=x86-64-v3 -ffp-contract=off)
endif()

# GLSL -> SPIR-V embedding (hlradc_embed_shaders) for the Vulkan baker.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(HlradcShaders)

# ---------------------------------------------------------------------------
# Strict warnings and platform hygiene, applied to project targets only (never to third parties).
# Link PRIVATE against hlradc_warnings from every project target.
# ---------------------------------------------------------------------------
add_library(hlradc_warnings INTERFACE)
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    # Covers both MSVC (cl.exe) and Clang-CL: UTF-8 source/execution charset (prevents C4819 on non-UTF-8
    # Windows locales), strict conformance, and no noisy Win32 min/max macros or CRT C4996 deprecations.
    target_compile_options(hlradc_warnings INTERFACE /W4 /utf-8)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        target_compile_options(hlradc_warnings INTERFACE /permissive-)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(hlradc_warnings INTERFACE -Wno-c2y-extensions)
    endif()
    target_compile_definitions(hlradc_warnings INTERFACE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    if(HLRADC_WARNINGS_AS_ERRORS)
        target_compile_options(hlradc_warnings INTERFACE /WX)
    endif()
else()
    target_compile_options(hlradc_warnings INTERFACE
        $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>)
    # Catch2's TEST_CASE expands __COUNTER__, which clang -Wpedantic flags as a C2y
    # extension. That is third-party macro noise, not a project defect.
    target_compile_options(hlradc_warnings INTERFACE
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-Wno-c2y-extensions>)
    if(WIN32)
        target_compile_definitions(hlradc_warnings INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(HLRADC_WARNINGS_AS_ERRORS)
        target_compile_options(hlradc_warnings INTERFACE
            $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Werror>)
    endif()
endif()

# Tests (development tree only): Catch2, enable_testing() and the repository lints, before the modules add theirs.
if(HLRADC_BUILD_TESTS)
    include("${PROJECT_SOURCE_DIR}/test/HlradcTesting.cmake")
endif()

# ---------------------------------------------------------------------------
# Modules, in five tiers (milestone 22, section 3; a lint of the development tree checks every include).
# Dependency direction: lower layers never depend on higher ones.
#   Tier 0  MathLib
#   Tier 1  BvhLib, BspLib (siblings, each on MathLib; BspLib's file functions are Tier 2)
#   Tier 2  ParallelLib (the thread pool, no project dependency);
#           SceneLib (Math, Bsp, Bvh, Parallel)  <-  CascadeLib (Scene, Bvh, Parallel)
#   Tier 3  VkBakerLib (the Vulkan baker: Scene, Cascade, Bvh, Parallel);
#           LightingLib (the run over the Vulkan baker, the CLI's settings: VkBaker, Scene, Cascade, Bsp)
#   Tier 4  app (Lighting, VkBaker, Scene, Bsp).
# ---------------------------------------------------------------------------
add_subdirectory(src/lib/MathLib)
add_subdirectory(src/lib/BspLib)
add_subdirectory(src/lib/BvhLib)
add_subdirectory(src/lib/ParallelLib)
add_subdirectory(src/lib/SceneLib)
add_subdirectory(src/lib/CascadeLib)
add_subdirectory(src/lib/VkBakerLib)
add_subdirectory(src/lib/LightingLib)
add_subdirectory(src/app)

# ---------------------------------------------------------------------------
# Install & CPack packaging (v0.1.0-alpha release archives)
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(FILES README.md LICENSE DESTINATION "${CMAKE_INSTALL_DOCDIR}")

set(CPACK_PACKAGE_NAME "hlradc")
set(CPACK_PACKAGE_VENDOR "hlradc")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "${PROJECT_DESCRIPTION}")
set(CPACK_PACKAGE_VERSION "${HLRADC_VERSION_STRING}")
set(CPACK_RESOURCE_FILE_LICENSE "${PROJECT_SOURCE_DIR}/LICENSE")
set(CPACK_RESOURCE_FILE_README "${PROJECT_SOURCE_DIR}/README.md")
if(WIN32)
    set(CPACK_GENERATOR "ZIP")
else()
    set(CPACK_GENERATOR "TGZ")
endif()
include(CPack)
