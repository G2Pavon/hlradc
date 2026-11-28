// GLSL twins of scene::kDilationOrthogonalWeight / kDilationDiagonalWeight
// (src/lib/SceneLib/include/scene/LuxelDilation.h). Bit-identical to the C++ values
// (shared_constants_probe.comp + a device test prove it).

#ifndef HLRADC_DILATION_CONSTANTS_GLSL
#define HLRADC_DILATION_CONSTANTS_GLSL

const float DILATION_ORTHOGONAL_WEIGHT = 1.0;
const float DILATION_DIAGONAL_WEIGHT = 0.5;

#endif
