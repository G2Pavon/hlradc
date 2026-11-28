# hlradc CLI driver; the binary lands in <build>/src/app/hlradc.
# The app creates the Vulkan baker itself (baker/VkBaker.h, the one header of baker/ it names; milestone 37), takes the
# CLI's settings from LightingLib and reads and writes the map with BspLib and SceneLib (milestone 43).
add_executable(hlradc main.cpp)
target_compile_definitions(hlradc PRIVATE HLRADC_VERSION_STRING="${HLRADC_VERSION_STRING}")
if(MSVC)
    target_sources(hlradc PRIVATE hlradc.manifest)
endif()
target_link_libraries(hlradc PRIVATE
    hlradc::BspLib
    hlradc::SceneLib
    hlradc::VkBakerLib
    hlradc::LightingLib
    hlradc_warnings)

include(GNUInstallDirs)
install(TARGETS hlradc RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

# The command line's contract: exit codes and messages (src/app/test/, development tree only). Label `cli`.
if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
