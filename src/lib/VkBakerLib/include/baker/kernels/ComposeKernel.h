#pragma once

// compose.comp: one invocation per luxel; out = direct + indirect[cell of the luxel] + ambient
// (a bounce source, or the final output of a GI bake).
// Bindings: 0 vec4 direct[], 1 vec4 indirect[] (per cell), 2 uint probe_of_sample[], 3 vec4 out[].

#include <baker/kernels/KernelInterface.h>

#include <cstddef>
#include <cstdint>

namespace hlradc::baker {

/// Local workgroup size of compose.comp.
inline constexpr std::uint32_t kComposeWorkgroupSize = 64;

/// ComposePushConstants::styles_and_style of style `style` of `styles` interleaved.
[[nodiscard]] constexpr std::uint32_t compose_styles_and_style(std::uint32_t styles, std::uint32_t style) noexcept {
    return (styles & 0xFFFFu) | (style << 16u);
}

/// Push constants of compose.comp; std430 layout, 32 bytes.
struct ComposePushConstants {
    std::uint32_t luxel_offset{0};  ///< First luxel of this dispatch.
    std::uint32_t luxel_count{0};   ///< Luxels in this dispatch.
    std::uint32_t cell_count{0};    ///< Real cells (indirect entries).
    /// Lightstyles interleaved in `direct` and `indirect` (milestone 13): the count in the low 16 bits
    /// (0 = 1, the single-style layout) and the style this dispatch composes in the high 16 bits.
    std::uint32_t styles_and_style{0};
    float ambient[4]{0.0f, 0.0f, 0.0f, 0.0f};  ///< rgb: flat floor added last; 0 for a bounce source.
};
static_assert(sizeof(ComposePushConstants) == 32);
static_assert(offsetof(ComposePushConstants, ambient) == 16);

inline constexpr KernelInterface kComposeKernel{"compose", 4, sizeof(ComposePushConstants), kComposeWorkgroupSize};

}  // namespace hlradc::baker
