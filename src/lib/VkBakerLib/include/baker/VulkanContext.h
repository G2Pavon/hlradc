#pragma once

#include <baker/VulkanError.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace hlradc::baker {

namespace detail {
struct DeviceCore;  // owns instance, device, command pool; shared with every child object
}

/// What the baker needs to know about a physical device.
struct DeviceInfo {
    std::string name;
    VkPhysicalDeviceType type{VK_PHYSICAL_DEVICE_TYPE_OTHER};
    std::uint32_t api_version{0};     ///< The device's Vulkan version (VK_MAKE_API_VERSION).
    std::uint32_t driver_version{0};
    std::uint32_t vendor_id{0};
    std::uint32_t device_id{0};
    std::optional<std::uint32_t> compute_queue_family;  ///< Empty: the device cannot run compute.
    VkDeviceSize device_local_bytes{0};                  ///< Total size of DEVICE_LOCAL heaps.
};

/// How to choose among several devices.
struct SelectionPolicy {
    std::optional<std::size_t> device_index;               ///< Use exactly this device (index into enumerate_devices()).
    std::optional<VkPhysicalDeviceType> preferred_type;    ///< Prefer this type when one is available.
};

struct ContextOptions {
    SelectionPolicy selection;
    /// Load VK_LAYER_KHRONOS_validation when it is installed. When it is not, creation still
    /// succeeds and VulkanContext::validation_active() reports false.
    bool enable_validation{false};
    /// With validation: also enable synchronization validation (catches missing barriers).
    bool synchronization_validation{true};
    /// On a device whose compute shaders run in waves wider than kPreferredComputeSubgroupSize lanes
    /// by default (AMD: 64) and that can be asked for a size (VK_EXT_subgroup_size_control, core in
    /// Vulkan 1.3; never required), every compute pipeline asks for that many (milestone 20 step 3.1).
    /// A wave stays in a loop until its slowest lane leaves, and the kernels' loops are BVH walks of
    /// very different lengths: with half the lanes, fewer wait (the cascade's first gather 18 % and the
    /// direct pass 26-30 % faster on a Radeon 780M). A kernel's results do not depend on it. false:
    /// the driver's default.
    bool narrow_compute_waves{true};
};

/// The widest wave the compute kernels want (ContextOptions::narrow_compute_waves).
inline constexpr std::uint32_t kPreferredComputeSubgroupSize = 32;

/// Device preference when several are usable: discrete (0) < integrated (1) < virtual (2) < CPU (3) < other (4).
[[nodiscard]] int device_type_rank(VkPhysicalDeviceType type) noexcept;

/// Human-readable one-line description of `info` (name, device kind, Vulkan API version, and VRAM).
[[nodiscard]] std::string describe_device(const DeviceInfo& info);

/// Picks a device: only devices with a compute queue and Vulkan >= 1.1 qualify. With
/// `policy.device_index` that exact device is returned if it qualifies (otherwise nullopt);
/// otherwise the preferred type if present, else the best-ranked type, first of equals.
[[nodiscard]] std::optional<std::size_t> select_device(std::span<const DeviceInfo> devices,
                                                       const SelectionPolicy& policy = {}) noexcept;

/// The queue family to use: among those with compute (and at least one queue), the one with
/// the fewest other capabilities (a dedicated compute queue beats a graphics one), then the lowest index.
[[nodiscard]] std::optional<std::uint32_t> pick_compute_queue_family(
    std::span<const VkQueueFamilyProperties> families) noexcept;

/// First memory type allowed by `type_bits` that has all `required` flags, preferring (among
/// those) one that also has all `preferred` flags.
[[nodiscard]] std::optional<std::uint32_t> find_memory_type(const VkPhysicalDeviceMemoryProperties& memory,
                                                            std::uint32_t type_bits, VkMemoryPropertyFlags required,
                                                            VkMemoryPropertyFlags preferred = 0) noexcept;

/// Every Vulkan device on the machine (also those that cannot run compute).
[[nodiscard]] VulkanExpected<std::vector<DeviceInfo>> enumerate_devices();

/// Diagnostics: the total number of validation messages that were still unread when a device was
/// torn down (messages emitted while destroying objects, e.g. leak reports, cannot be inspected
/// any other way). A test can compare the value before and after a scope.
[[nodiscard]] std::size_t validation_messages_at_shutdown() noexcept;

/// True if the Khronos validation layer can be loaded.
[[nodiscard]] bool validation_layer_available();

/// A headless Vulkan 1.1+ compute context: instance, one device, its compute queue and a
/// command pool. Move-only. Every object created from it (buffers, pipelines, ...) shares
/// ownership of the underlying device, so the device outlives them whatever the destruction
/// order. A context, like Vulkan's queue and command pool, is for use from one thread at a time.
class VulkanContext {
public:
    [[nodiscard]] static VulkanExpected<VulkanContext> create(const ContextOptions& options = {});

    VulkanContext(VulkanContext&&) noexcept;
    VulkanContext& operator=(VulkanContext&&) noexcept;
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;
    ~VulkanContext();

    [[nodiscard]] const DeviceInfo& info() const noexcept;
    [[nodiscard]] std::uint32_t instance_api_version() const noexcept;  ///< Version the instance was created with.

    [[nodiscard]] VkInstance instance() const noexcept;
    [[nodiscard]] VkPhysicalDevice physical_device() const noexcept;
    [[nodiscard]] VkDevice device() const noexcept;
    [[nodiscard]] VkQueue queue() const noexcept;
    [[nodiscard]] std::uint32_t queue_family() const noexcept;
    [[nodiscard]] VkCommandPool command_pool() const noexcept;
    [[nodiscard]] const VkPhysicalDeviceLimits& limits() const noexcept;
    [[nodiscard]] const VkPhysicalDeviceMemoryProperties& memory_properties() const noexcept;
    /// The largest single vkAllocateMemory the device accepts (maxMemoryAllocationSize); 0 if unknown.
    [[nodiscard]] VkDeviceSize max_allocation_size() const noexcept;
    /// The subgroup size the compute pipelines of this device ask for, or 0: the driver's default
    /// (ContextOptions::narrow_compute_waves).
    [[nodiscard]] std::uint32_t compute_subgroup_size() const noexcept;

    /// Whether the validation layer is loaded (see ContextOptions::enable_validation).
    [[nodiscard]] bool validation_active() const noexcept;
    /// Warnings and errors reported by the validation layer since creation / the last clear.
    [[nodiscard]] std::vector<std::string> validation_messages() const;
    void clear_validation_messages() const;

    /// TEST HOOK: makes the `nth` next submission (1 = the very next one; 0 = none) behave as if
    /// the GPU queue had been reset before it completed (its completion marker comes back wrong),
    /// so run_commands() reports VK_ERROR_DEVICE_LOST. The work itself still runs. Real resets
    /// cannot be provoked safely.
    void simulate_lost_submission_for_testing(std::uint32_t nth) const noexcept;
    /// Test hook: lowers maxStorageBufferRange and maxMemoryAllocationSize (never raises them), for
    /// every handle of this device, to emulate a smaller GPU.
    void restrict_buffer_limits_for_testing(std::uint32_t max_storage_buffer_range,
                                            VkDeviceSize max_allocation_size) const noexcept;

    /// Another handle to the same device (cheap). Objects that need the context later, such
    /// as BvhTracer, keep one; the device is destroyed when the last handle or child goes.
    [[nodiscard]] VulkanContext share() const { return VulkanContext(core_); }

    /// Shared ownership of the device, for child objects.
    [[nodiscard]] const std::shared_ptr<detail::DeviceCore>& core() const noexcept { return core_; }

private:
    explicit VulkanContext(std::shared_ptr<detail::DeviceCore> core) noexcept : core_(std::move(core)) {}
    std::shared_ptr<detail::DeviceCore> core_;
};

}  // namespace hlradc::baker
