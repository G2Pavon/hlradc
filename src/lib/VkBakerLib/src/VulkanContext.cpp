#include <baker/VulkanContext.h>

#include "DeviceCore.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <string_view>

namespace hlradc::baker {

using detail::DeviceCore;

namespace {

bool usable(const DeviceInfo& d) noexcept {
    return d.compute_queue_family.has_value() && d.api_version >= VK_API_VERSION_1_1;
}

std::atomic<std::size_t> g_messages_at_shutdown{0};

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

bool layer_present(const char* name) {
    std::uint32_t count = 0;
    if (vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkLayerProperties> layers(count);
    if (vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS) return false;
    return std::any_of(layers.begin(), layers.begin() + count,
                       [&](const VkLayerProperties& l) { return std::string_view(l.layerName) == name; });
}

/// Is `extension` offered by the implementation/loader (layer == nullptr) or by `layer`?
bool instance_extension_present(const char* extension, const char* layer) {
    std::uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(layer, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkExtensionProperties> props(count);
    if (vkEnumerateInstanceExtensionProperties(layer, &count, props.data()) != VK_SUCCESS) return false;
    return std::any_of(props.begin(), props.begin() + count,
                       [&](const VkExtensionProperties& p) { return std::string_view(p.extensionName) == extension; });
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    auto* core = static_cast<DeviceCore*>(user);
    // The Vulkan loader reports through the same messenger, e.g. "Skipping this driver" for every
    // installed ICD whose hardware is absent. That is chatter about the machine, not a finding
    // about our use of the API.
    if (data && data->pMessageIdName && std::string_view(data->pMessageIdName) == "Loader Message") return VK_FALSE;
    const char* level = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "error" : "warning";
    const std::lock_guard<std::mutex> lock(core->message_mutex);
    // Keep the message id (a VUID such as VUID-vkCmdCopyBuffer-..., or SYNC-HAZARD-...): it is what
    // identifies the finding, and it is not part of the message text.
    std::string text = level;
    if (data && data->pMessageIdName) text += std::string(" [") + data->pMessageIdName + "]";
    text += ": ";
    text += data && data->pMessage ? data->pMessage : "(no message)";
    core->messages.push_back(std::move(text));
    return VK_FALSE;  // never abort the call that triggered the message
}

VkDebugUtilsMessengerCreateInfoEXT messenger_info(DeviceCore* core) {
    VkDebugUtilsMessengerCreateInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debug_callback;
    info.pUserData = core;
    return info;
}

/// Creates core.instance (and the debug messenger when validation is wanted and installed).
VulkanExpected<void> create_instance(DeviceCore& core, bool want_validation, bool want_sync_validation) {
    std::uint32_t loader_version = VK_API_VERSION_1_0;
    if (const VkResult r = vkEnumerateInstanceVersion(&loader_version); r != VK_SUCCESS) {
        return vk_fail(r, "vkEnumerateInstanceVersion");
    }
    if (loader_version < VK_API_VERSION_1_1) {
        return std::unexpected(VulkanError{VK_ERROR_INCOMPATIBLE_DRIVER, "the Vulkan loader is older than 1.1"});
    }
    core.instance_api_version = std::min<std::uint32_t>(loader_version, VK_API_VERSION_1_2);

    std::vector<const char*> layers;
    std::vector<const char*> extensions;
    bool validation = false;
    bool use_layer_settings = false;  // preferred: VK_EXT_layer_settings
    bool use_validation_features = false;  // fallback for older layers: VK_EXT_validation_features (deprecated)
    if (want_validation && layer_present(kValidationLayer) &&
        (instance_extension_present(VK_EXT_DEBUG_UTILS_EXTENSION_NAME, nullptr) ||
         instance_extension_present(VK_EXT_DEBUG_UTILS_EXTENSION_NAME, kValidationLayer))) {
        validation = true;
        layers.push_back(kValidationLayer);
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        if (want_sync_validation) {
            if (instance_extension_present(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME, kValidationLayer)) {
                use_layer_settings = true;
                extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
            } else if (instance_extension_present(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME, kValidationLayer)) {
                use_validation_features = true;
                extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            }
        }
    }

#ifndef HLRADC_VERSION_MAJOR
#define HLRADC_VERSION_MAJOR 0
#define HLRADC_VERSION_MINOR 1
#define HLRADC_VERSION_PATCH 0
#endif

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "hlradc";
    app.applicationVersion = VK_MAKE_VERSION(HLRADC_VERSION_MAJOR, HLRADC_VERSION_MINOR, HLRADC_VERSION_PATCH);
    app.pEngineName = "hlradc";
    app.engineVersion = VK_MAKE_VERSION(HLRADC_VERSION_MAJOR, HLRADC_VERSION_MINOR, HLRADC_VERSION_PATCH);
    app.apiVersion = core.instance_api_version;

    // Messages from vkCreateInstance / vkDestroyInstance themselves need the messenger info in pNext.
    VkDebugUtilsMessengerCreateInfoEXT messenger = messenger_info(&core);

    // Synchronization validation. "validate_sync" checks barriers between commands; the shader-access
    // heuristic additionally tracks what shaders read and write through descriptors, which is how a
    // missing "shader write -> copy read" barrier is caught.
    const VkBool32 enabled = VK_TRUE;
    const VkLayerSettingEXT settings[] = {
        {kValidationLayer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &enabled},
        {kValidationLayer, "syncval_shader_accesses_heuristic", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &enabled},
    };
    VkLayerSettingsCreateInfoEXT layer_settings{};
    layer_settings.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT;
    layer_settings.settingCount = static_cast<std::uint32_t>(std::size(settings));
    layer_settings.pSettings = settings;

    const VkValidationFeatureEnableEXT enables[] = {VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
    VkValidationFeaturesEXT features{};
    features.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    features.enabledValidationFeatureCount = 1;
    features.pEnabledValidationFeatures = enables;

    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    info.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    info.ppEnabledLayerNames = layers.data();
    info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    if (validation) {
        info.pNext = &messenger;
        if (use_layer_settings) messenger.pNext = &layer_settings;
        else if (use_validation_features) messenger.pNext = &features;
    }

    if (const VkResult r = vkCreateInstance(&info, nullptr, &core.instance); r != VK_SUCCESS) {
        core.instance = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateInstance");
    }

    if (validation) {
        const auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(core.instance, "vkCreateDebugUtilsMessengerEXT"));
        core.destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(core.instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (create && core.destroy_messenger) {
            const VkDebugUtilsMessengerCreateInfoEXT permanent = messenger_info(&core);
            if (create(core.instance, &permanent, nullptr, &core.messenger) == VK_SUCCESS) core.validation_active = true;
        }
    }
    return {};
}

DeviceInfo describe(VkPhysicalDevice device) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device, &props);

    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, families.data());

    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(device, &memory);

    DeviceInfo d;
    d.name = props.deviceName;
    d.type = props.deviceType;
    d.api_version = props.apiVersion;
    d.driver_version = props.driverVersion;
    d.vendor_id = props.vendorID;
    d.device_id = props.deviceID;
    d.compute_queue_family = pick_compute_queue_family(families);
    for (std::uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
        if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) d.device_local_bytes += memory.memoryHeaps[i].size;
    }
    return d;
}

VulkanExpected<std::vector<VkPhysicalDevice>> physical_devices(VkInstance instance) {
    std::uint32_t count = 0;
    if (const VkResult r = vkEnumeratePhysicalDevices(instance, &count, nullptr); r != VK_SUCCESS) {
        return vk_fail(r, "vkEnumeratePhysicalDevices");
    }
    std::vector<VkPhysicalDevice> devices(count);
    if (count > 0) {
        if (const VkResult r = vkEnumeratePhysicalDevices(instance, &count, devices.data());
            r != VK_SUCCESS && r != VK_INCOMPLETE) {
            return vk_fail(r, "vkEnumeratePhysicalDevices");
        }
        devices.resize(count);
    }
    return devices;
}

}  // namespace

// ---------------------------------------------------------------------------
// result_name
// ---------------------------------------------------------------------------
std::string result_name(VkResult result) {
    switch (result) {
#define HLRADC_VK_NAME(code) case code: return #code;
        HLRADC_VK_NAME(VK_SUCCESS)
        HLRADC_VK_NAME(VK_NOT_READY)
        HLRADC_VK_NAME(VK_TIMEOUT)
        HLRADC_VK_NAME(VK_INCOMPLETE)
        HLRADC_VK_NAME(VK_ERROR_OUT_OF_HOST_MEMORY)
        HLRADC_VK_NAME(VK_ERROR_OUT_OF_DEVICE_MEMORY)
        HLRADC_VK_NAME(VK_ERROR_INITIALIZATION_FAILED)
        HLRADC_VK_NAME(VK_ERROR_DEVICE_LOST)
        HLRADC_VK_NAME(VK_ERROR_MEMORY_MAP_FAILED)
        HLRADC_VK_NAME(VK_ERROR_LAYER_NOT_PRESENT)
        HLRADC_VK_NAME(VK_ERROR_EXTENSION_NOT_PRESENT)
        HLRADC_VK_NAME(VK_ERROR_FEATURE_NOT_PRESENT)
        HLRADC_VK_NAME(VK_ERROR_INCOMPATIBLE_DRIVER)
        HLRADC_VK_NAME(VK_ERROR_TOO_MANY_OBJECTS)
        HLRADC_VK_NAME(VK_ERROR_FORMAT_NOT_SUPPORTED)
        HLRADC_VK_NAME(VK_ERROR_FRAGMENTED_POOL)
        HLRADC_VK_NAME(VK_ERROR_UNKNOWN)
        HLRADC_VK_NAME(VK_ERROR_OUT_OF_POOL_MEMORY)
#undef HLRADC_VK_NAME
        default: return "VK_RESULT_" + std::to_string(static_cast<int>(result));
    }
}

// ---------------------------------------------------------------------------
// Pure selection helpers
// ---------------------------------------------------------------------------
int device_type_rank(VkPhysicalDeviceType type) noexcept {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 0;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return 3;
        default: return 4;
    }
}

std::string describe_device(const DeviceInfo& info) {
    const char* kind = "GPU";
    switch (info.type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: kind = "discrete GPU"; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: kind = "integrated GPU"; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: kind = "virtual GPU"; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: kind = "software CPU"; break;
        default: kind = "other device"; break;
    }
    const std::uint32_t major = VK_API_VERSION_MAJOR(info.api_version);
    const std::uint32_t minor = VK_API_VERSION_MINOR(info.api_version);
    std::string out = info.name + " (" + kind + ", Vulkan " + std::to_string(major) + "." + std::to_string(minor);
    if (info.device_local_bytes >= (VkDeviceSize{1} << 20)) {
        out += ", " + std::to_string(info.device_local_bytes >> 20) + " MiB";
    }
    out += ")";
    return out;
}

std::optional<std::size_t> select_device(std::span<const DeviceInfo> devices, const SelectionPolicy& policy) noexcept {
    if (policy.device_index) {
        const std::size_t i = *policy.device_index;
        if (i < devices.size() && usable(devices[i])) return i;
        return std::nullopt;
    }
    if (policy.preferred_type) {
        for (std::size_t i = 0; i < devices.size(); ++i) {
            if (usable(devices[i]) && devices[i].type == *policy.preferred_type) return i;
        }
    }
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (!usable(devices[i])) continue;
        if (!best || device_type_rank(devices[i].type) < device_type_rank(devices[*best].type)) best = i;
    }
    return best;
}

std::optional<std::uint32_t> pick_compute_queue_family(std::span<const VkQueueFamilyProperties> families) noexcept {
    std::optional<std::uint32_t> best;
    int best_extra = 0;
    for (std::uint32_t i = 0; i < families.size(); ++i) {
        const VkQueueFamilyProperties& f = families[i];
        if (!(f.queueFlags & VK_QUEUE_COMPUTE_BIT) || f.queueCount == 0) continue;
        const int extra = std::popcount(f.queueFlags & ~static_cast<VkQueueFlags>(VK_QUEUE_COMPUTE_BIT));
        if (!best || extra < best_extra) {
            best = i;
            best_extra = extra;
        }
    }
    return best;
}

std::optional<std::uint32_t> find_memory_type(const VkPhysicalDeviceMemoryProperties& memory, std::uint32_t type_bits,
                                              VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) noexcept {
    std::optional<std::uint32_t> fallback;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if (!(type_bits & (1u << i))) continue;
        const VkMemoryPropertyFlags flags = memory.memoryTypes[i].propertyFlags;
        if ((flags & required) != required) continue;
        if ((flags & preferred) == preferred) return i;
        if (!fallback) fallback = i;
    }
    return fallback;
}

// ---------------------------------------------------------------------------
// DeviceCore
// ---------------------------------------------------------------------------

std::size_t validation_messages_at_shutdown() noexcept { return g_messages_at_shutdown.load(); }

detail::DeviceCore::~DeviceCore() {
    if (device) {
        vkDeviceWaitIdle(device);
        if (marker_buffer) vkDestroyBuffer(device, marker_buffer, nullptr);
        if (marker_memory) vkFreeMemory(device, marker_memory, nullptr);
        if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    // A messenger is a child of the instance and must go first. Messages emitted by
    // vkDestroyInstance itself still reach us: the same callback is chained into the
    // instance create info (see create_instance).
    if (messenger && destroy_messenger) destroy_messenger(instance, messenger, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
    g_messages_at_shutdown.fetch_add(messages.size());
}

bool validation_layer_available() {
    return layer_present(kValidationLayer) && (instance_extension_present(VK_EXT_DEBUG_UTILS_EXTENSION_NAME, nullptr) ||
                                               instance_extension_present(VK_EXT_DEBUG_UTILS_EXTENSION_NAME, kValidationLayer));
}

VulkanExpected<std::vector<DeviceInfo>> enumerate_devices() {
    DeviceCore core;  // its destructor tears the temporary instance down
    if (auto r = create_instance(core, false, false); !r) return std::unexpected(std::move(r.error()));
    auto devices = physical_devices(core.instance);
    if (!devices) return std::unexpected(std::move(devices.error()));
    std::vector<DeviceInfo> infos;
    infos.reserve(devices->size());
    for (VkPhysicalDevice d : *devices) infos.push_back(describe(d));
    return infos;
}

// ---------------------------------------------------------------------------
// VulkanContext
// ---------------------------------------------------------------------------
VulkanExpected<VulkanContext> VulkanContext::create(const ContextOptions& options) {
    auto core = std::make_shared<DeviceCore>();
    if (auto r = create_instance(*core, options.enable_validation, options.synchronization_validation); !r) {
        return std::unexpected(std::move(r.error()));
    }

    auto devices = physical_devices(core->instance);
    if (!devices) return std::unexpected(std::move(devices.error()));
    std::vector<DeviceInfo> infos;
    infos.reserve(devices->size());
    for (VkPhysicalDevice d : *devices) infos.push_back(describe(d));

    const std::optional<std::size_t> chosen = select_device(infos, options.selection);
    if (!chosen) {
        std::string msg =
            options.selection.device_index
                ? "the requested Vulkan device does not exist or cannot run compute with Vulkan >= 1.1"
                : "no Vulkan device with a compute queue and API version >= 1.1 was found";
        if (infos.empty()) {
            msg += " (no Vulkan physical devices detected; install or update a Vulkan 1.1+ graphics driver)";
        } else {
            msg += " (detected: ";
            for (std::size_t i = 0; i < infos.size(); ++i) {
                if (i > 0) msg += "; ";
                msg += describe_device(infos[i]);
                if (!infos[i].compute_queue_family) msg += " [no compute queue]";
            }
            msg += ")";
        }
        return std::unexpected(VulkanError{VK_ERROR_INCOMPATIBLE_DRIVER, std::move(msg)});
    }

    core->physical_device = (*devices)[*chosen];
    core->info = infos[*chosen];
    core->queue_family = *core->info.compute_queue_family;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(core->physical_device, &properties);
    core->limits = properties.limits;
    vkGetPhysicalDeviceMemoryProperties(core->physical_device, &core->memory);
    {
        VkPhysicalDeviceMaintenance3Properties maintenance3{};
        maintenance3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &maintenance3;
        vkGetPhysicalDeviceProperties2(core->physical_device, &properties2);  // core in Vulkan 1.1
        core->max_allocation_size = maintenance3.maxMemoryAllocationSize;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = core->queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    // Core Vulkan 1.1 compute needs no optional features or extensions. One is used when the device has
    // it (ContextOptions::narrow_compute_waves): VK_EXT_subgroup_size_control, to ask for waves of
    // kPreferredComputeSubgroupSize lanes where the default is wider.
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT subgroup_control{};
    subgroup_control.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
    const char* const subgroup_extension = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    bool narrow = false;
    if (options.narrow_compute_waves) {
        std::uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(core->physical_device, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> available(count);
        vkEnumerateDeviceExtensionProperties(core->physical_device, nullptr, &count, available.data());
        const bool present = std::any_of(available.begin(), available.end(), [&](const VkExtensionProperties& e) {
            return std::string_view(e.extensionName) == subgroup_extension;
        });
        if (present) {
            VkPhysicalDeviceFeatures2 features2{};
            features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features2.pNext = &subgroup_control;
            vkGetPhysicalDeviceFeatures2(core->physical_device, &features2);
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT control{};
            control.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
            VkPhysicalDeviceSubgroupProperties subgroup{};
            subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            subgroup.pNext = &control;
            VkPhysicalDeviceProperties2 properties2{};
            properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            properties2.pNext = &subgroup;
            vkGetPhysicalDeviceProperties2(core->physical_device, &properties2);
            narrow = subgroup_control.subgroupSizeControl == VK_TRUE &&
                     (control.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                     subgroup.subgroupSize > kPreferredComputeSubgroupSize && control.minSubgroupSize <= kPreferredComputeSubgroupSize &&
                     control.maxSubgroupSize >= kPreferredComputeSubgroupSize &&
                     // (a workgroup may hold at most maxComputeWorkgroupSubgroups subgroups: the kernels' are 64 wide)
                     static_cast<std::uint64_t>(control.maxComputeWorkgroupSubgroups) * kPreferredComputeSubgroupSize >= 64;
        }
    }
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (narrow) {
        subgroup_control = VkPhysicalDeviceSubgroupSizeControlFeaturesEXT{};
        subgroup_control.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        subgroup_control.subgroupSizeControl = VK_TRUE;
        device_info.pNext = &subgroup_control;
        device_info.enabledExtensionCount = 1;
        device_info.ppEnabledExtensionNames = &subgroup_extension;
        core->compute_subgroup_size = kPreferredComputeSubgroupSize;
    }
    if (const VkResult r = vkCreateDevice(core->physical_device, &device_info, nullptr, &core->device); r != VK_SUCCESS) {
        core->device = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateDevice");
    }
    vkGetDeviceQueue(core->device, core->queue_family, 0, &core->queue);

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = core->queue_family;
    if (const VkResult r = vkCreateCommandPool(core->device, &pool_info, nullptr, &core->command_pool); r != VK_SUCCESS) {
        core->command_pool = VK_NULL_HANDLE;
        return vk_fail(r, "vkCreateCommandPool");
    }

    return VulkanContext(std::move(core));
}

VulkanContext::VulkanContext(VulkanContext&&) noexcept = default;
VulkanContext& VulkanContext::operator=(VulkanContext&&) noexcept = default;
VulkanContext::~VulkanContext() = default;

const DeviceInfo& VulkanContext::info() const noexcept { return core_->info; }
std::uint32_t VulkanContext::instance_api_version() const noexcept { return core_->instance_api_version; }
VkInstance VulkanContext::instance() const noexcept { return core_->instance; }
VkPhysicalDevice VulkanContext::physical_device() const noexcept { return core_->physical_device; }
VkDevice VulkanContext::device() const noexcept { return core_->device; }
VkQueue VulkanContext::queue() const noexcept { return core_->queue; }
std::uint32_t VulkanContext::queue_family() const noexcept { return core_->queue_family; }
VkCommandPool VulkanContext::command_pool() const noexcept { return core_->command_pool; }
const VkPhysicalDeviceLimits& VulkanContext::limits() const noexcept { return core_->limits; }
const VkPhysicalDeviceMemoryProperties& VulkanContext::memory_properties() const noexcept { return core_->memory; }
VkDeviceSize VulkanContext::max_allocation_size() const noexcept { return core_->max_allocation_size; }
std::uint32_t VulkanContext::compute_subgroup_size() const noexcept { return core_->compute_subgroup_size; }
bool VulkanContext::validation_active() const noexcept { return core_->validation_active; }

std::vector<std::string> VulkanContext::validation_messages() const {
    const std::lock_guard<std::mutex> lock(core_->message_mutex);
    return core_->messages;
}

void VulkanContext::clear_validation_messages() const {
    const std::lock_guard<std::mutex> lock(core_->message_mutex);
    core_->messages.clear();
}

void VulkanContext::simulate_lost_submission_for_testing(std::uint32_t nth) const noexcept {
    core_->simulate_lost = nth;
}

void VulkanContext::restrict_buffer_limits_for_testing(std::uint32_t max_storage_buffer_range,
                                                       VkDeviceSize max_allocation_size) const noexcept {
    core_->limits.maxStorageBufferRange = std::min(core_->limits.maxStorageBufferRange, max_storage_buffer_range);
    core_->max_allocation_size =
        core_->max_allocation_size == 0 ? max_allocation_size : std::min(core_->max_allocation_size, max_allocation_size);
}

}  // namespace hlradc::baker
