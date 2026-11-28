#pragma once

// A constexpr model of the GLSL/Vulkan std430 buffer layout rules (Vulkan spec,
// "Offset and Stride Assignment"), restricted to the member kinds the GPU
// structs use. It exists so the CPU structs can be checked against the rules at
// compile time instead of against numbers copied by hand:
//
//   * a scalar (float, uint) has base alignment 4 and size 4;
//   * a vec3 has base alignment 16 but size 12, so a scalar that follows it
//     lands in the 4 bytes behind it (offset + 12), never in padding;
//   * a vec4 has base alignment 16 and size 16;
//   * a member's offset is the running end rounded up to its base alignment;
//   * a struct's alignment is the largest member alignment (std430, unlike
//     std140, does not round it up to 16), its size is the end of the last
//     member rounded up to that alignment, and that size is the array stride.
//
// The `scalar` block layout (VK_EXT_scalar_block_layout, core in Vulkan 1.2)
// gives the same offsets for structs laid out like ours, because every vec3 is
// followed by a 4-byte scalar and starts on a 16-byte boundary anyway.

#include <array>
#include <cstddef>
#include <cstdint>

namespace hlradc::bvh::std430 {

struct MemberType {
    std::uint32_t alignment;
    std::uint32_t size;
};

inline constexpr MemberType kScalar{4, 4};   // float / int / uint
inline constexpr MemberType kVec2{8, 8};
inline constexpr MemberType kVec3{16, 12};
inline constexpr MemberType kVec4{16, 16};

[[nodiscard]] constexpr std::uint32_t align_up(std::uint32_t value, std::uint32_t alignment) noexcept {
    return (value + alignment - 1) / alignment * alignment;
}

template <std::size_t N>
struct StructLayout {
    std::array<std::uint32_t, N> offsets{};
    std::uint32_t alignment{1};
    std::uint32_t size{0};  ///< Also the stride of an array of this struct.
};

template <std::size_t N>
[[nodiscard]] constexpr StructLayout<N> layout_of(const std::array<MemberType, N>& members) noexcept {
    StructLayout<N> out;
    std::uint32_t end = 0;
    for (std::size_t i = 0; i < N; ++i) {
        out.offsets[i] = align_up(end, members[i].alignment);
        end = out.offsets[i] + members[i].size;
        if (members[i].alignment > out.alignment) out.alignment = members[i].alignment;
    }
    out.size = align_up(end, out.alignment);
    return out;
}

}  // namespace hlradc::bvh::std430
