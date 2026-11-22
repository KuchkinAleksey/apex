#pragma once

#include "apex/localization.hpp"
#include "global_graph.hpp"
#include "inference.hpp"
#include "local_graph.hpp"
#include "types.hpp"
#include "utils.hpp"

#include <atomic>
#include <cstdint>

namespace apex {
    struct VisualEstimatorImpl : VisualEstimator, VisualEstimator::Initializer {
        // The actual pipeline behind VisualEstimator::process: runs on worker thread 2
        // (the local graph's worker), where it does the real per-frame work.
        void process(const Frame& frame);

        GpuContext gpu; // brings Vulkan up before the Nets and tears it down after them
        SceneEncoder encoder;
        PoseDecoder decoder;

        DebugTracer tracer;

        GlobalGraph global;
        LocalGraph local;

        Event<const Trajectory&> trajectory_changed;
        Event<uint32_t> frame_skipped;
        Event<uint32_t> odometry_lost;
        Event<const Trajectory&> relocalized;
        Event<uint32_t, const Pose&> keyframe_added;
        Event<uint32_t> keyframe_evicted;

        // full_reset() (any thread) -> applied at the top of the next process() on thread 2.
        // 0 = none, 1 = keep pose, 2 = also zero the pose
        std::atomic<int> reset_request{ 0 };
    };

    VisualEstimatorImpl& instance();
} // namespace apex
