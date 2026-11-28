#pragma once

// The BVH as the shaders walk it (bvh_traversal.glsl): the 4-wide collapse of the binary BVH
// (bvh/WideBvh.h, milestone 18 step 1.C). The triangles are the binary BVH's, uploaded as they are;
// the push constants' node counts stay the binary BVH's (shaders use them only to tell an empty BVH).

#include <baker/Transfer.h>
#include <baker/VulkanResources.h>
#include <bvh/BvhTypes.h>
#include <bvh/WideBvh.h>

#include <string_view>

namespace hlradc::baker {

[[nodiscard]] inline VulkanExpected<StorageBuffer> upload_bvh_nodes(const VulkanContext& context, const bvh::Bvh& bvh,
                                                                    std::string_view what = "the BVH nodes") {
    const bvh::WideBvh wide = bvh::build_wide_bvh(bvh);
    return upload_array<bvh::GpuWideNode>(context, wide.nodes, what);
}

}  // namespace hlradc::baker
