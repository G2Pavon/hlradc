#pragma once

// Host <-> device transfers (split from baker/VulkanResources.h in milestone 22 step 5.4): storage
// buffers uploaded through a staging buffer, after a check that the device can hold them, and device
// buffers read back.

#include <baker/VulkanContext.h>
#include <baker/VulkanResources.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hlradc::baker {

/// Checks, before anything is allocated, that a storage buffer of `bytes` can exist on this device:
/// at most maxStorageBufferRange (the largest range a shader can bind) and maxMemoryAllocationSize.
/// Otherwise fails with VK_ERROR_OUT_OF_DEVICE_MEMORY and a message naming `what` (e.g. "the BVH
/// nodes"), the size and the limit.
[[nodiscard]] VulkanExpected<void> check_storage_buffer_size(const VulkanContext& context, std::uint64_t bytes,
                                                             std::string_view what);

/// Upload `bytes` (a whole number of `element_size`-byte elements) to a device-local
/// storage buffer through a staging buffer. `what` names the data in size errors.
[[nodiscard]] VulkanExpected<StorageBuffer> upload_storage(const VulkanContext& context,
                                                           std::span<const std::byte> bytes, std::size_t element_size,
                                                           std::string_view what = "a storage buffer");

template <class T>
[[nodiscard]] VulkanExpected<StorageBuffer> upload_array(const VulkanContext& context, std::span<const T> elements,
                                                         std::string_view what = "a storage buffer") {
    static_assert(std::is_trivially_copyable_v<T>);
    return upload_storage(context, std::as_bytes(elements), sizeof(T), what);
}

/// Copy `size_bytes` starting at `offset` of a device buffer back to host memory.
[[nodiscard]] VulkanExpected<std::vector<std::byte>> read_back(const VulkanContext& context, const Buffer& device_buffer,
                                                              VkDeviceSize offset, VkDeviceSize size_bytes);

}  // namespace hlradc::baker
