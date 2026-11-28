# MathLib (hlradc::math): pure linear algebra, zero project dependencies.
# Header-only, hence an INTERFACE library.
add_library(MathLib INTERFACE)
add_library(hlradc::MathLib ALIAS MathLib)
target_include_directories(MathLib INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(MathLib INTERFACE cxx_std_23)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
