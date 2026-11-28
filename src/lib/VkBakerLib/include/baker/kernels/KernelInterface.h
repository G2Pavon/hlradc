#pragma once

// The host side of a compute shader's interface, one header per kernel in baker/kernels/: the
// shader's name in the registry, its storage-buffer bindings (set 0, bindings 0..binding_count-1),
// its push-constant block (a std430 struct, size and offsets static_assert'ed in its header and
// compared with the SPIR-V by tst_ShaderLayout), its workgroup size and its specialization
// constants. tst_KernelInterfaces checks every KernelInterface against the embedded SPIR-V.

#include <cstdint>
#include <string_view>

namespace hlradc::baker {

struct KernelInterface {
    std::string_view shader;            ///< Name in the shader registry (find_shader).
    std::uint32_t binding_count{0};     ///< Storage buffers at set 0, bindings [0, binding_count).
    std::uint32_t push_constant_bytes{0};
    std::uint32_t workgroup_size{0};    ///< layout(local_size_x = ...); y = z = 1.

    /// Workgroups that cover `threads` invocations.
    [[nodiscard]] constexpr std::uint32_t groups_for(std::uint64_t threads) const noexcept {
        return static_cast<std::uint32_t>((threads + workgroup_size - 1) / workgroup_size);
    }
};

}  // namespace hlradc::baker
