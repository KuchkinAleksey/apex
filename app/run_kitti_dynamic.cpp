// KITTI demo, growing memory: the map keeps the whole path and re-stitches it after every closure,
// so memory grows with the sequence. This is the build to score against ground truth; see
// run_kitti_static.cpp for the bounded one. This file is only the memory model.
//
// The dense path is derived, never mutated: the immutable frame-to-frame motion `rel` is kept and
// re-integrated, snapping to the corrected keyframe poses, which makes a correction idempotent.
// Mutating poses in place would feed each correction back into the state it was measured from, so
// successive closures would compound.

#include "run_kitti.hpp"

#include <cstdint>
#include <fstream>
#include <vector>

class DynamicMemoryPolicy {
public:
    const std::vector<apex::Pose>& trajectory() const { return view_traj; }

    // Capture the immutable frame-to-frame motion. Recent rel is refined until the frame leaves the
    // window and then frozen; a re-anchor never touches it.
    void take_window(const apex::Trajectory& t, std::vector<Keyframe>& keyframes) {
        if (t.id.empty()) return;
        ensure(t.id.back());
        for (size_t i = 1; i < t.id.size(); ++i)
            if (t.id[i - 1] + 1 == t.id[i]) // consecutive: a real odometry step
                rel[t.id[i]] = apex::Pose(t.pose[i - 1].inverse() * t.pose[i]);
        rebuild(keyframes);
    }

    // The corrected keyframes are the anchors; move them, then re-integrate the dense path onto them.
    void take_correction(const apex::Trajectory& kf, std::vector<Keyframe>& keyframes) {
        for (size_t i = 0; i < kf.id.size(); ++i) move_keyframe(keyframes, kf.id[i], kf.pose[i]);
        rebuild(keyframes);
    }

    // Growing: forget nothing, just recolor what the backend dropped.
    void evict(uint32_t id, std::vector<Keyframe>& keyframes) {
        if (Keyframe* k = find(keyframes, id)) k->evicted = true;
    }

    Stats stats(const std::vector<Keyframe>& keyframes, const std::vector<apex::Pose>& gt) const {
        return make_stats(view_traj, gt, keyframes.size(), gt);
    }

    // The derived trajectory re-anchored on every corrected landmark, so it is also the one to score.
    // KITTI 3x4 row-major, planar: yaw about the vertical axis, no height, pitch or roll.
    void dump(const char* path) const {
        std::ofstream f(path);
        f << std::scientific;
        for (const apex::Pose& p : view_traj) {
            const float c = p.linear()(0, 0);
            const float s2 = p.linear()(1, 0);
            const float x = p.translation().x();
            const float z = p.translation().y();
            f << c << ' ' << 0.f << ' ' << -s2 << ' ' << x << ' '
              << 0.f << ' ' << 1.f << ' ' << 0.f << ' ' << 0.f << ' '
              << s2 << ' ' << 0.f << ' ' << c << ' ' << z << "\n";
        }
    }

private:
    void ensure(uint32_t id) {
        if (id >= rel.size()) rel.resize(id + 1, apex::Pose::Identity());
    }

    // Integrate odometry, snapping to the corrected pose at every live keyframe. The only residual is
    // a bounded seam where a block's integrated end meets the next anchor: its own drift, not
    // compounded. An evicted keyframe is drawn but no longer anchors, since its pose is stale.
    void rebuild(const std::vector<Keyframe>& keyframes) {
        view_traj.resize(rel.size());
        apex::Pose cur = apex::Pose::Identity();
        for (uint32_t id = 0; id < rel.size(); ++id) {
            if (id > 0) cur = cur * rel[id];
            if (const Keyframe* k = find(keyframes, id); k && !k->evicted) cur = k->pose;
            view_traj[id] = cur;
        }
    }

    std::vector<apex::Pose> rel;       // immutable frame-to-frame motion (the odometry backbone)
    std::vector<apex::Pose> view_traj; // re-integration snapping to the corrected keyframes (drawn and scored)
};

int main(int argc, char* argv[]) { return run_sequence<DynamicMemoryPolicy>(argc, argv); }
