#pragma once

#include "apex/localization.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

struct Metrics {
    float ate_m = 0.f;
    float rot_deg = 0.f;
    float dist_m = 0.f;
};

inline float yaw_of(const apex::Pose& p) {
    return std::atan2(p.linear()(1, 0), p.linear()(0, 0));
}

inline Metrics compute_metrics(const std::vector<apex::Pose>& est, const std::vector<apex::Pose>& gt) {
    constexpr float pi = std::numbers::pi_v<float>;
    Metrics out;
    const int n = static_cast<int>(std::min(est.size(), gt.size()));
    if (n < 2) return out;

    // ATE: RMS position residual after a rigid, unit-scale 2D alignment of est onto gt.
    Eigen::Vector2f mx = Eigen::Vector2f::Zero();
    Eigen::Vector2f my = Eigen::Vector2f::Zero();
    for (int i = 0; i < n; ++i) { mx += est[i].translation(); my += gt[i].translation(); }
    mx /= static_cast<float>(n);
    my /= static_cast<float>(n);
    float cross = 0.f;
    float dot = 0.f;
    for (int i = 0; i < n; ++i) {
        const Eigen::Vector2f a = est[i].translation() - mx;
        const Eigen::Vector2f b = gt[i].translation() - my;
        cross += a.x() * b.y() - a.y() * b.x();
        dot += a.x() * b.x() + a.y() * b.y();
    }
    const float theta = std::atan2(cross, dot);
    const float c = std::cos(theta);
    const float s = std::sin(theta);
    double se = 0.0;
    for (int i = 0; i < n; ++i) {
        const Eigen::Vector2f a = est[i].translation() - mx;
        se += std::pow(c * a.x() - s * a.y() + my.x() - gt[i].translation().x(), 2)
            + std::pow(s * a.x() + c * a.y() + my.y() - gt[i].translation().y(), 2);
    }
    out.ate_m = std::sqrt(static_cast<float>(se / n));

    // Orientation error: mean geodesic yaw error after removing the best global offset.
    double ss = 0.0;
    double cc = 0.0;
    for (int i = 0; i < n; ++i) {
        const float d = yaw_of(gt[i]) - yaw_of(est[i]);
        ss += std::sin(d);
        cc += std::cos(d);
    }
    const float off = std::atan2(static_cast<float>(ss), static_cast<float>(cc));
    double err = 0.0;
    for (int i = 0; i < n; ++i)
        err += std::abs(std::remainder(yaw_of(est[i]) + off - yaw_of(gt[i]), 2.f * pi));
    out.rot_deg = static_cast<float>(err / n) * 180.f / pi;

    double dist = 0.0;
    for (int i = 1; i < n; ++i) dist += (gt[i].translation() - gt[i - 1].translation()).norm();
    out.dist_m = static_cast<float>(dist);
    return out;
}

inline float path_length(const std::vector<apex::Pose>& traj) {
    double d = 0.0;
    for (size_t i = 1; i < traj.size(); ++i)
        d += (traj[i].translation() - traj[i - 1].translation()).norm();
    return static_cast<float>(d);
}
