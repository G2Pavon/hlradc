#pragma once

// Internal: the shared owner of a Vulkan instance, device and command pool.

#include <baker/VulkanContext.h>

#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace hlradc::baker {
class DirectFamilyProfile;
struct SubmissionMeter;  // SubmissionMeter.h
}  // namespace hlradc::baker

namespace hlradc::baker::detail {

struct DeviceCore {
    VkInstance instance{};
    VkDebugUtilsMessengerEXT messenger{};
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger{};
    std::uint32_t instance_api_version{0};

    VkPhysicalDevice physical_device{};
    VkDevice device{};
    VkQueue queue{};
    std::uint32_t queue_family{0};
    VkCommandPool command_pool{};

    DeviceInfo info;
    VkPhysicalDeviceLimits limits{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDeviceSize max_allocation_size{0};  // maxMemoryAllocationSize (Vulkan 1.1 maintenance3); 0 = unknown
    // The subgroup size every compute pipeline asks for (VK_EXT_subgroup_size_control; milestone 20 step
    // 3.1), or 0: the driver's default (ContextOptions::narrow_compute_waves).
    std::uint32_t compute_subgroup_size{0};
    bool validation_active{false};

    mutable std::mutex message_mutex;
    std::vector<std::string> messages;

    std::mutex queue_mutex;  // vkQueueSubmit needs external synchronization

    // Completion markers (see run_commands / submit_commands): host-visible words, one slot per
    // submission in flight; the last command of every submission fills its slot with that
    // submission's sequence number. Created on first use; raw handles (a Buffer would own this core
    // and form a cycle), destroyed with the device.
    static constexpr std::uint32_t kMarkerSlots = 16;
    VkBuffer marker_buffer{};
    VkDeviceMemory marker_memory{};
    volatile std::uint32_t* marker_mapped{nullptr};
    bool marker_coherent{false};
    std::uint32_t marker_busy{0};  // bit k: slot k belongs to a submission not yet waited for
    std::uint32_t submission_sequence{0};
    std::uint32_t simulate_lost{0};  // test hook: the N-th next submission writes a wrong marker
    // Called by run_commands after each successful wait (the GPU has just gone idle and the host is
    // about to work): BackgroundSubmissions keeps independent GPU work in the queue through it.
    // Set and cleared by its owner on the context's thread.
    std::function<void()> after_wait;
    // What run_commands measures while one is installed (SubmissionMeter.h; milestone 24 phase 0.2): wall time
    // against the submission's own GPU time. Set and restored by RunMeterScope on the context's thread.
    SubmissionMeter* run_meter{nullptr};
    DirectFamilyProfile* direct_family_profile{nullptr};  // scoped to the hidden bake benchmark

    DeviceCore() = default;
    DeviceCore(const DeviceCore&) = delete;
    DeviceCore& operator=(const DeviceCore&) = delete;
    DeviceCore(DeviceCore&&) = delete;
    DeviceCore& operator=(DeviceCore&&) = delete;
    ~DeviceCore();
};

}  // namespace hlradc::baker::detail
