// KITTI demo, bounded memory: the map mirrors only what the estimator holds right now -- the live
// window it is solving and the keyframes it can relocalize against. Memory tracks the estimator's,
// not the sequence length; see run_kitti_dynamic.cpp for the growing build. This file is only the
// memory model; the queues, drawing and loop live in Map, Viewer and run_sequence.

#include "run_kitti.hpp"

#include <algorithm>
#include <vector>

class StaticMemoryPolicy {
public:
    const std::vector<apex::Pose>& trajectory() const { return window; }

    // The window is the trajectory: replace it each frame, the old poses simply drop.
    void take_window(const apex::Trajectory& t, std::vector<Keyframe>&) {
        window.assign(t.pose.begin(), t.pose.end());
    }

    // A correction just moves the landmark poses; nothing dense hangs off them here.
    void take_correction(const apex::Trajectory& kf, std::vector<Keyframe>& keyframes) {
        for (size_t i = 0; i < kf.id.size(); ++i) move_keyframe(keyframes, kf.id[i], kf.pose[i]);
    }

    // Bounded: follow the backend and drop what it drops.
    void evict(uint32_t id, std::vector<Keyframe>& keyframes) {
        keyframes.erase(std::remove_if(keyframes.begin(), keyframes.end(),
            [id](const Keyframe& k) { return k.id == id; }),
            keyframes.end());
    }

    // No dense path to score, so ATE is over the keyframes still held: their corrected poses vs GT.
    Stats stats(const std::vector<Keyframe>& keyframes, const std::vector<apex::Pose>& gt) const {
        std::vector<apex::Pose> est;
        std::vector<apex::Pose> est_gt;
        for (const Keyframe& k : keyframes)
            if (k.id < gt.size()) { est.push_back(k.pose); est_gt.push_back(gt[k.id]); }
        return make_stats(est, est_gt, keyframes.size(), gt);
    }

private:
    std::vector<apex::Pose> window; // the poses the local graph is solving right now
};

int main(int argc, char* argv[]) { return run_sequence<StaticMemoryPolicy>(argc, argv); }
