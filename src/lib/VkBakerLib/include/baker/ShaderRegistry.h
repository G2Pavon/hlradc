#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace hlradc::baker {

/// A compute shader compiled to SPIR-V at build time and embedded in the binary.
struct EmbeddedShader {
    std::string_view name;                 ///< File stem of the .comp source, e.g. "bvh_layout_probe".
    std::span<const std::uint32_t> spirv;  ///< Complete SPIR-V module, ready for vkCreateShaderModule.
};

/// Every shader built into this library. The table is generated from the shader
/// list in CMake, so a shader cannot be compiled yet missing from it.
[[nodiscard]] std::span<const EmbeddedShader> embedded_shaders() noexcept;

/// The SPIR-V of the shader called `name`, or nullopt.
[[nodiscard]] std::optional<std::span<const std::uint32_t>> find_shader(std::string_view name) noexcept;

}  // namespace hlradc::baker
