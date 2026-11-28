# BspLib (hlradc::bsp): GoldSrc BSP v30 reader/writer, luxel rectangle
# reconstruction and entity extraction. Never references Vulkan or baker code.
# Depends strictly on MathLib: it knows nothing about scenes, bakers or lights.
add_library(BspLib STATIC
    src/BspReader.cpp
    src/BspWriter.cpp
    src/BrushModels.cpp
    src/EntityParser.cpp
    src/FaceGeometry.cpp
    src/LightingLump.cpp
    src/CoplanarEdges.cpp
    src/LightmapCharts.cpp
    src/LightmapEncoding.cpp
    src/FaceLuxelGeometry.cpp
    src/BspTree.cpp
    src/Pvs.cpp)
add_library(hlradc::BspLib ALIAS BspLib)
target_include_directories(BspLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(BspLib
    PUBLIC  hlradc::MathLib
    PRIVATE hlradc_warnings)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
