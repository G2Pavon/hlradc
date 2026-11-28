# SceneLib (hlradc::scene): DTO / contract layer between map data and bakers
# (value objects, the bake's result types and its observer) plus the adapter that assembles a
# BakeScene from a parsed BSP. Depends on MathLib, BspLib, BvhLib and
# ParallelLib (the thread pool); none of those know anything about this library.
add_library(SceneLib STATIC
    src/ShadowAa.cpp
    src/BspEntityTranslator.cpp
    src/BspLightingWriter.cpp
    src/GpuPacking.cpp
    src/BakeResult.cpp
    src/LightingRun.cpp
    src/FitStyles.cpp
    src/RadFiles.cpp
    src/LightStyles.cpp
    src/BspSceneBuilder.cpp
    src/builder/MapSettings.cpp
    src/builder/FaceRoles.cpp
    src/builder/SceneFaces.cpp
    src/builder/LuxelPlacement.cpp
    src/builder/FacePolygons.cpp
    src/builder/OccludersAndEmitters.cpp
    src/builder/LuxelValidity.cpp
    src/builder/DirtPoints.cpp
    src/builder/EdgeAoBuilder.cpp
    src/builder/LuxelContinuation.cpp
    src/builder/FootprintBuilder.cpp
    src/builder/SharedEdgeCellsBuilder.cpp
    src/builder/ShadingNormals.cpp
    src/builder/PvsCandidates.cpp
    src/builder/SmoothEdgeBuilder.cpp
    src/CandidateSets.cpp
    src/EmitterLightmaps.cpp
    src/EmitterSampling.cpp
    src/Footprint.cpp
    src/SampleScene.cpp
    src/SceneValidation.cpp
    src/SmoothEdges.cpp
    src/EdgeConsensus.cpp
    src/LuxelDilation.cpp
    src/FitSampling.cpp
    src/LightmapFit.cpp
    src/LightmapFitStage.cpp
    src/LuxelFactor.cpp
    src/LightmapFitApply.cpp
    src/LightmapFitPrepare.cpp
    src/builder/FitTopologyBuilder.cpp
    src/Texlights.cpp)
add_library(hlradc::SceneLib ALIAS SceneLib)
target_include_directories(SceneLib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(SceneLib
    PUBLIC  hlradc::MathLib hlradc::BspLib hlradc::BvhLib hlradc::ParallelLib
    PRIVATE hlradc_warnings)

if(HLRADC_BUILD_TESTS)
    add_subdirectory(test)
endif()
