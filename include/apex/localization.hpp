#pragma once

#include <Eigen/Geometry>

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <vector>

namespace apex {
    struct Sealed {
        Sealed(const Sealed&) = delete;
        Sealed& operator=(const Sealed&) = delete;
        Sealed(Sealed&&) = delete;
        Sealed& operator=(Sealed&&) = delete;
    protected:
        Sealed() = default;
        ~Sealed() = default;
    };

    using Pose = Eigen::Transform<float, 2, 1>;
    using ImageData = std::shared_ptr<const uint8_t[]>;

    struct Trajectory {
        std::vector<uint32_t> id;
        std::vector<Pose> pose;
    };

    struct Frame {
        Frame(int width, int height) : width(width), height(height) {}

        ImageData data;
        uint32_t id = 0;
        const int width;
        const int height;
    };

    struct VisualEstimator : Sealed {
        // Hand a frame to the estimator. Non-blocking: it enqueues the frame and returns;
        // the pipeline runs on a worker thread. `frame.data` must stay valid
        // until the `on_trajectory_changed` callback fires for that frame.
        void process(const Frame& frame);

        // Clear the map and start it fresh. By default the odometry keeps its current
        // pose; reset_pose also returns the origin to (0, 0) with zero heading.
        void full_reset(bool reset_pose=false);

        void on_trajectory_changed(std::function<void(const Trajectory&)> cb);
        void on_frame_skipped(std::function<void(uint32_t)> cb);
        void on_odometry_lost(std::function<void(uint32_t)> cb);
        void on_relocalized(std::function<void(const Trajectory&)> cb);
        void on_keyframe_added(std::function<void(uint32_t id, const Pose& pose)> cb);
        void on_keyframe_evicted(std::function<void(uint32_t)> cb);

        struct Initializer : Sealed {
            // [required]
            Initializer& scene_encoder(const char* param, const char* bin);
            Initializer& pose_decoder(const char* param, const char* bin, const char* primitives);

            // [features]
            Initializer& relocalization(bool enable) noexcept;
            Initializer& debug(bool enable) noexcept;

            // [local_graph_parameters]
            Initializer& local_graph_free_poses(int poses) noexcept;
            Initializer& local_graph_anchor_poses(int poses) noexcept;
            Initializer& local_graph_min_edge_similarity(float value) noexcept;
            Initializer& local_graph_optimizer_damping(float value) noexcept;
            Initializer& local_graph_max_optimizer_iterations(int value) noexcept;
            Initializer& local_graph_optimizer_tolerance(float value) noexcept;
            Initializer& local_graph_variance_floor(float value) noexcept;
            Initializer& new_landmark_max_similarity(float value) noexcept;

            // [global_graph_parameters]
            Initializer& global_graph_max_landmarks(int landmarks) noexcept;
            Initializer& global_graph_min_loop_similarity(float value) noexcept;
            Initializer& global_graph_min_loop_gap(int frames) noexcept;
            Initializer& global_graph_odometry_weight(float value) noexcept;
            Initializer& global_graph_gap_weight(float value) noexcept;
            Initializer& global_graph_optimizer_damping(float value) noexcept;
            Initializer& global_graph_max_optimizer_iterations(int value) noexcept;
            Initializer& global_graph_optimizer_tolerance(float value) noexcept;
            Initializer& global_graph_variance_floor(float value) noexcept;
            Initializer& global_graph_max_loop_weight(float value) noexcept;
            Initializer& global_graph_min_loop_confirmations(int observations) noexcept;

            VisualEstimator& initialize();
        };
    };

    VisualEstimator::Initializer& create_estimator();
} // namespace apex
