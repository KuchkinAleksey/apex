#pragma once

#include "apex/localization.hpp"

#include <ncnn/mat.h>
#include <Eigen/Core>

#include <cstdint>
#include <optional>

namespace apex {
    using MotionPrimitives = Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>;

    struct Embedding {
        ncnn::Mat pooled; // L2-normalized descriptor (place recognition)
        ncnn::Mat spatial; // /16 feature map (consumed by the decoder)
    };

    // Gaussian belief over the relative planar motion (dx, dz, dyaw) between two frames
    struct MotionDistribution {
        Eigen::Vector3f mean;
        Eigen::Vector3f var;
    };

    struct PlaceDescriptor {
        ncnn::Mat pooled; // same as Embedding::pooled, the L2-normalized place descriptor
        uint32_t id;
    };

    // A frame promoted out of the local graph: a new landmark, or evidence of a revisit
    struct Keyframe {
        Embedding embedding;         // carried so the global graph can decode and match against it
        Pose pose;
        Pose rel_from_prev;          // motion from the previous landmark to this frame
        Eigen::Matrix3f information; // inverse covariance of rel_from_prev, accumulated along the chain
        uint32_t id;
        uint32_t matched_id;         // when !in_map: the landmark this frame recognized
        bool in_map;                 // new landmark (a graph node), else a revisit (folds into one edge)
        bool after_gap = false;      // first landmark after a lost-recovery; its odometry edge is soft
    };

    enum class TrackingStatus {
        Ok,      // the frame linked to the window and extended it
        Skipped, // the frame matched nothing; its pose is unknown and the window is unchanged
        Lost,    // a whole free window failed in a row; the window was reset and resumed from the last pose
    };

    // What tracking one frame produced: the current window, plus a keyframe when the frame earns one
    struct TrackingResult {
        Trajectory sliding_window;
        std::optional<Keyframe> keyframe; // set only when the frame is new ground or a revisit, else empty
        TrackingStatus status = TrackingStatus::Ok;
    };
} // namespace apex
