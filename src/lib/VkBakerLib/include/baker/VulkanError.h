#pragma once

#include <vulkan/vulkan.h>

#include <expected>
#include <string>
#include <utility>

namespace hlradc::baker {

/// A failed Vulkan operation or an invalid request to the Vulkan layer. Nothing in this
/// library throws; every fallible call returns a VulkanExpected.
struct VulkanError {
    VkResult result{VK_SUCCESS};  ///< The Vulkan code, or VK_ERROR_UNKNOWN for non-Vulkan failures.
    std::string message;          ///< What was being done, e.g. "vkCreateBuffer".
};

template <class T>
using VulkanExpected = std::expected<T, VulkanError>;

/// "VK_ERROR_OUT_OF_DEVICE_MEMORY", ...; "VK_RESULT_<n>" for codes this table does not know.
[[nodiscard]] std::string result_name(VkResult result);

[[nodiscard]] inline std::unexpected<VulkanError> vk_fail(VkResult result, const std::string& what) {
    return std::unexpected(VulkanError{result, what + " failed: " + result_name(result)});
}

/// A failure that is not a Vulkan result (bad argument, precondition not met).
[[nodiscard]] inline std::unexpected<VulkanError> vk_invalid(std::string message) {
    return std::unexpected(VulkanError{VK_ERROR_UNKNOWN, std::move(message)});
}

}  // namespace hlradc::baker
