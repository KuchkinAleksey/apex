#pragma once

#include "metrics.hpp"

#include "apex/localization.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

// One keyframe marker: where it is, and whether the backend has since dropped it (drawn dimmed).
struct Keyframe { uint32_t id; apex::Pose pose; bool evicted = false; };

inline Keyframe* find(std::vector<Keyframe>& ks, uint32_t id) {
    for (Keyframe& k : ks) if (k.id == id) return &k;
    return nullptr;
}
inline const Keyframe* find(const std::vector<Keyframe>& ks, uint32_t id) {
    for (const Keyframe& k : ks) if (k.id == id) return &k;
    return nullptr;
}
inline void move_keyframe(std::vector<Keyframe>& ks, uint32_t id, const apex::Pose& pose) {
    if (Keyframe* k = find(ks, id)) k->pose = pose;
    else ks.push_back({ id, pose });
}

// The overlay's numbers, computed here from the data and formatted by the Viewer.
struct Stats {
    size_t keyframes = 0;
    float path_m = 0.f;
    bool has_ate = false;
    float ate_m = 0.f;
    float rot_deg = 0.f;
};

// ATE/orientation vs GT when enough poses match; always the path length and keyframe count.
inline Stats make_stats(const std::vector<apex::Pose>& est, const std::vector<apex::Pose>& est_gt,
    size_t keyframes, const std::vector<apex::Pose>& gt) {
    Stats s;
    s.keyframes = keyframes;
    s.path_m = path_length(gt);
    if (est.size() >= 2) {
        const Metrics m = compute_metrics(est, est_gt);
        s.has_ate = true;
        s.ate_m = m.ate_m;
        s.rot_deg = m.rot_deg;
    }
    return s;
}

// A thread-safe hand-off: worker threads push events, the main thread drains and applies them.
// A vector rather than a queue, because draining is one swap followed by one linear pass.
template<class Event>
class EventQueue {
public:
    void push(Event e) {
        std::scoped_lock lk(mutex);
        pending.push_back(std::move(e));
    }
    template<class Apply>
    void drain(Apply&& apply) {
        std::vector<Event> batch;
        { std::scoped_lock lk(mutex); batch.swap(pending); }
        for (Event& e : batch) apply(e);
    }
private:
    std::mutex mutex;
    std::vector<Event> pending;
};

template<class MemoryPolicy>
class Map {
public:
    // Backend events (worker threads) -> queues.
    void on_window(const apex::Trajectory& t) { windows.push(t); mark(); }
    void on_correction(const apex::Trajectory& kf) { corrections.push(kf); mark(); }
    void on_keyframe_added(uint32_t id, const apex::Pose& pose) { added.push({ id, pose }); mark(); }
    void on_keyframe_evicted(uint32_t id) { evicted.push(id); mark(); }

    void reserve_gt(size_t n) { gt.reserve(n); }
    void add_gt(const apex::Pose& p) { gt.push_back(p); }

    // Main thread: apply everything queued, then refresh the metric. The drain order keeps the
    // backend's invariants: window poses and new keyframes exist before the corrections that
    // reference them; evictions come last.
    void sync() {
        if (!dirty.load(std::memory_order_acquire)) return; // idle frame = one atomic load
        dirty.store(false, std::memory_order_release);
        windows.drain([this](const apex::Trajectory& w) { policy.take_window(w, keyframes); });
        added.drain([this](const Keyframe& k) { if (!find(keyframes, k.id)) keyframes.push_back(k); });
        corrections.drain([this](const apex::Trajectory& c) { policy.take_correction(c, keyframes); });
        evicted.drain([this](uint32_t id) { policy.evict(id, keyframes); });
        latest_stats = policy.stats(keyframes, gt);
    }

    const std::vector<apex::Pose>& trajectory() const { return policy.trajectory(); }
    const Stats& stats() const { return latest_stats; }

    // Forward dump to the policy when it has one (the dynamic map scores; the static one does not).
    template<class P = MemoryPolicy>
    auto dump(const char* path) const -> decltype(std::declval<const P&>().dump(path)) {
        policy.dump(path);
    }

    std::vector<Keyframe> keyframes; // the map's keyframes (markers); an evicted one may linger, recolored
    std::vector<apex::Pose> gt;      // full ground-truth reference

private:
    void mark() { dirty.store(true, std::memory_order_release); }

    MemoryPolicy policy;
    Stats latest_stats;
    std::atomic<bool> dirty{ false };
    EventQueue<apex::Trajectory> windows;
    EventQueue<apex::Trajectory> corrections;
    EventQueue<Keyframe> added;
    EventQueue<uint32_t> evicted;
};
