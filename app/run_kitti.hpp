#pragma once

#include "viewer.hpp"

#include "apex/localization.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

class KITTISequence {
public:
    explicit KITTISequence(const char* image_dir, const char* gt_path = nullptr) {
        for (const auto& e : std::filesystem::directory_iterator(image_dir))
            if (e.path().extension() == ".png")
                files.push_back(e.path().string());
        std::sort(files.begin(), files.end());

        if (gt_path) gt_stream.open(gt_path);
    }

    bool next() {
        if (current.read_id >= files.size()) return false;

        current.image = cv::imread(files[current.read_id], cv::IMREAD_GRAYSCALE);
        if (has_gt()) {
            for (int k = 0; k < 12; ++k)
                gt_stream >> current.gt_raw[k];
            current.gt_pose = Eigen::Translation2f(current.gt_raw[3], current.gt_raw[11])
                * Eigen::Rotation2Df(std::atan2(current.gt_raw[8], current.gt_raw[0]));
        }
        current.id = current.read_id;
        current.read_id += 1;

        return true;
    }

    const cv::Mat& image() const { return current.image; }
    uint32_t id() const { return static_cast<uint32_t>(current.id); }
    size_t frame_count() const { return files.size(); }
    bool has_gt() const { return gt_stream.is_open(); }
    const apex::Pose& gt_pose() const { return current.gt_pose; }

private:
    std::vector<std::string> files;
    std::ifstream gt_stream;
    struct {
        cv::Mat image;
        float gt_raw[12];
        apex::Pose gt_pose;
        size_t id = 0;
        size_t read_id = 0;
    } current;
};

template<class Factory>
decltype(auto) make_or_die(Factory&& factory) {
    try {
        return factory();
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        std::exit(1);
    }
}

inline void load_frame(apex::Frame& frame, const cv::Mat& image, uint32_t id) {
    frame.data = apex::ImageData(image.data, [keep = image](const uint8_t*) {});
    frame.id = id;
}

// Parse "A:B" into two frame indices.
inline bool parse_range(std::string_view s, uint32_t& a, uint32_t& b) {
    const size_t colon = s.find(':');
    if (colon == std::string_view::npos) return false;
    const auto ra = std::from_chars(s.data(), s.data() + colon, a);
    const auto rb = std::from_chars(s.data() + colon + 1, s.data() + s.size(), b);
    return ra.ec == std::errc{} && rb.ec == std::errc{};
}

// Drive one KITTI run through the estimator into a Map<Policy>, drawn by the Viewer. Policy is the
// only thing that changes between demos (bounded vs growing); everything here is shared.
template<class Policy>
int run_sequence(int argc, char* argv[]) {
    // Only a policy that keeps the whole path can write it out (KITTI format, on exit).
    constexpr bool can_dump = requires (Map<Policy>& m, const char* p) { m.dump(p); };

    // Optional gap injection to exercise loss and recovery: --skip A:B withholds frames [A, B) from the
    // estimator (the sequence still reads them all), so the view jump trips odometry_lost. Repeatable.
    std::vector<std::pair<uint32_t, uint32_t>> skips;
    std::vector<char*> pos;
    for (int i = 0; i < argc; ++i) {
        uint32_t a = 0, b = 0;
        if (std::string_view(argv[i]) == "--skip" && i + 1 < argc && parse_range(argv[i + 1], a, b)) {
            skips.push_back({ a, b });
            ++i; // consume the range that followed the flag
        } else {
            pos.push_back(argv[i]);
        }
    }
    argc = static_cast<int>(pos.size());
    argv = pos.data();

    if (argc < 7) {
        std::cout << "usage: " << argv[0]
            << " <encoder.param> <encoder.bin>"
            << " <decoder.param> <decoder.bin> <motion_primitives>"
            << " <image_dir> [gt_poses.txt" << (can_dump ? " [out_poses.txt]" : "") << "]"
            << " [--skip A:B ...]\n";
        return 1;
    }

    auto seq = make_or_die([&] {
        return KITTISequence(argv[6], argc >= 8 ? argv[7] : nullptr);
    });

    static Map<Policy> map;
    static Viewer viewer;
    map.reserve_gt(seq.frame_count()); // full-length gt reference, claimed once

    auto& estimator = make_or_die([&]() -> apex::VisualEstimator& {
        auto& initializer = apex::create_estimator()
            .scene_encoder(argv[1], argv[2])
            .pose_decoder(argv[3], argv[4], argv[5]);
        return initializer.relocalization(true)
            .global_graph_max_landmarks(128)
            .global_graph_min_loop_similarity(0.85f)
            .global_graph_max_optimizer_iterations(30)
            .debug(true)
            .initialize();
    });

    std::atomic<bool> push_next = true;

    estimator.on_trajectory_changed([&push_next](const apex::Trajectory& t) {
        map.on_window(t);
        push_next.store(true, std::memory_order_release);
    });
    estimator.on_frame_skipped([](uint32_t id) {
        std::cout << std::format("skipped frame {} (pose unknown)\n", id);
    });
    estimator.on_odometry_lost([](uint32_t id) {
        std::cout << std::format("Lost at frame {} -- resuming odometry from the last pose\n", id);
    });
    estimator.on_relocalized([](const apex::Trajectory& kf) {
        map.on_correction(kf);
        std::cout << std::format("Relocalized ({} keyframes)\n", kf.id.size());
    });
    estimator.on_keyframe_added([](uint32_t id, const apex::Pose& pose) { map.on_keyframe_added(id, pose); });
    estimator.on_keyframe_evicted([](uint32_t id) { map.on_keyframe_evicted(id); });

    if (!seq.next()) return 0;

    apex::Frame frame(seq.image().cols, seq.image().rows);

    bool paused = false;
    while (true) {
        if (!paused && push_next.load(std::memory_order_acquire)) {
            while (seq.next()) {
                const uint32_t fid = seq.id();
                const bool in_gap = std::any_of(skips.begin(), skips.end(),
                    [fid](const auto& r) { return fid >= r.first && fid < r.second; });
                if (in_gap) continue; // read but withhold, so the estimator sees a jump
                viewer.image(seq.image());
                if (seq.has_gt()) map.add_gt(seq.gt_pose());
                load_frame(frame, seq.image(), seq.id());
                estimator.process(frame);
                push_next.store(false, std::memory_order_release);
                break;
            }
            // sequence exhausted: seq.next() stays false, nothing is fed, the map holds until esc
        }

        map.sync();                             // apply queued backend events, refresh the metric
        const int key = viewer.render(map, paused); // draw the map (follows the pose), show the window
        if (key == 27) break;                   // esc: the only way out
        if (key == ' ') paused = !paused;       // space: pause / resume
        viewer.on_key(key);                     // 'f' follow, 'k' keyframes
    }

    map.sync(); // drain whatever landed last

    if constexpr (can_dump) {
        if (argc >= 9) {
            map.dump(argv[8]);
            std::cout << std::format("wrote {}\n", argv[8]);
        }
    }
    return 0;
}
