#pragma once

#include "map.hpp"

#include "apex/localization.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <cmath>
#include <format>
#include <string>
#include <vector>

class Viewport {
public:
    Viewport(int width, int height) : center(width * 0.5f, height * 0.5f) {}

    cv::Point2f to_px(cv::Point2f w) const { return origin() + flip(w) * scale; }
    cv::Point2f to_world(cv::Point2f p) const { return flip(p - origin()) / scale; }

    void pan_by(cv::Point2f d) { pan += d; }
    void zoom_at(cv::Point2f anchor, float factor) {
        const cv::Point2f w = to_world(anchor);
        scale *= factor;
        pan = anchor - center - flip(w) * scale;
    }
    void follow(cv::Point2f world) { pan = -flip(world) * scale; }
private:
    static cv::Point2f flip(cv::Point2f p) { return { p.x, -p.y }; }
    cv::Point2f origin() const { return center + pan; }
    cv::Point2f center;
    float scale = 10.f;
    cv::Point2f pan{ 0, 0 };
};

// The window and everything drawn into it. It renders a Map -- ground truth, the estimated
// trajectory, the keyframes, the current pose, the overlay -- and owns the camera and input. Follow
// mode rides the current pose; it starts on, a drag turns it off, and 'f' toggles it.
class Viewer {
public:
    explicit Viewer(int map_size = 500) : viewport(map_size, map_size) {
        odometry_view.create(map_size, map_size, CV_8UC3);
        cv::namedWindow(ov_name, cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback(ov_name, &Viewer::on_mouse, this);
    }

    void image(const cv::Mat& img) { cv::cvtColor(img, image_view, cv::COLOR_GRAY2BGR); }
    void on_key(int key) {
        if (key == 'k' || key == 'K') show_keyframes = !show_keyframes;
        if (key == 'f' || key == 'F') follow_mode = !follow_mode;
    }

    // Draw the whole map and show the window; returns the pressed key.
    template<class Map>
    int render(const Map& map, bool paused) {
        if (follow_mode && !map.trajectory().empty())
            viewport.follow(xy(map.trajectory().back()));

        odometry_view.setTo(bg_color);
        draw_polyline(map.gt, gt_color, 1);              // ground truth: line only
        draw_polyline(map.trajectory(), est_color, 2);
        if (show_keyframes)
            for (const Keyframe& k : map.keyframes)      // orange while held, grey once dropped
                draw_frustum(k.pose, k.evicted ? evicted_color : landmark_color, 11.f);
        if (!map.trajectory().empty())
            draw_frustum(map.trajectory().back(), pose_color, 16.f); // current pose

        draw_overlay(map.stats());
        draw_text("esc  exit      space  pause      f  follow      k  keyframes", 1);
        if (paused) draw_text("PAUSED", 2);
        return show();
    }

private:
    static constexpr const char* ov_name = "odometry_view";
    static constexpr const char* iv_name = "image_view";
    static constexpr float zoom_step = 1.15f;
    static constexpr float zoom_step_inv = 1.0f / zoom_step;

    static inline const cv::Scalar bg_color{ 26, 26, 26 };
    static inline const cv::Scalar text_color{ 210, 210, 210 };
    static inline const cv::Scalar gt_color{ 150, 150, 150 };    // ground-truth path (line only)
    static inline const cv::Scalar est_color{ 40, 70, 210 };     // estimated path (red)
    static inline const cv::Scalar pose_color{ 0, 150, 255 };    // current pose (orange)
    static inline const cv::Scalar landmark_color{ 0, 150, 255 };// keyframes the map holds (orange)
    static inline const cv::Scalar evicted_color{ 90, 90, 110 }; // keyframes dropped by the backend (dim grey)

    int show() {
        cv::imshow(ov_name, odometry_view);
        if (!image_view.empty()) cv::imshow(iv_name, image_view);
        return cv::pollKey();
    }

    // Format the overlay numbers (data comes from the map; wording and layout live here).
    void draw_overlay(const Stats& s) {
        std::string line;
        if (s.has_ate)
            line = std::format("ATE {:.1f} m   {:.1f} deg   path {:.0f} m   {} keyframes",
                               s.ate_m, s.rot_deg, s.path_m, s.keyframes);
        else if (s.path_m > 0.f)
            line = std::format("path {:.0f} m   {} keyframes", s.path_m, s.keyframes);
        else
            line = std::format("{} keyframes", s.keyframes);
        draw_text(line, 0);
    }

    void draw_text(const std::string& s, int line) {
        cv::putText(odometry_view, s, { 10, 20 + 18 * line }, cv::FONT_HERSHEY_SIMPLEX, 0.45,
            text_color, 1, cv::LINE_AA);
    }

    static cv::Point2f xy(const apex::Pose& p) { return { p.translation().x(), p.translation().y() }; }

    void draw_polyline(const std::vector<apex::Pose>& v, cv::Scalar color, int thickness) {
        if (v.empty()) return;
        cv::Point prev(viewport.to_px(xy(v.front())));
        for (size_t i = 1; i < v.size(); ++i) {
            const cv::Point cur(viewport.to_px(xy(v[i])));
            cv::line(odometry_view, prev, cur, color, thickness, cv::LINE_AA);
            prev = cur;
        }
    }

    void draw_frustum(const apex::Pose& p, cv::Scalar color, float px) {
        const Eigen::Vector2f c = p.translation();
        const Eigen::Vector2f f = p.linear() * Eigen::Vector2f(0.f, 1.f); // heading in world
        const cv::Point2f o = viewport.to_px({ c.x(), c.y() });
        const cv::Point2f fp = viewport.to_px({ c.x() + f.x(), c.y() + f.y() });
        cv::Point2f d = fp - o; // heading in screen space
        const float n = std::hypot(d.x, d.y);
        if (n < 1e-3f) { cv::circle(odometry_view, o, 2, color, 1, cv::LINE_AA); return; }
        d *= px / n; // forward, px long
        const cv::Point2f sp(-d.y, d.x); // screen perpendicular
        const std::vector<cv::Point> shape = {
            cv::Point(o),                  // apex at the camera
            cv::Point(o + d + sp * 0.55f), // far plane, one side
            cv::Point(o + d - sp * 0.55f), // far plane, other side
        };
        cv::polylines(odometry_view, shape, true, color, 1, cv::LINE_AA);
    }

    static void on_mouse(int e, int x, int y, int flags, void* self) {
        static_cast<Viewer*>(self)->mouse_callback(e, x, y, flags);
    }
    void mouse_callback(int e, int x, int y, int flags) {
        if (e == cv::EVENT_LBUTTONDOWN) { dragging = true; drag = { x, y }; follow_mode = false; }
        else if (e == cv::EVENT_LBUTTONUP) { dragging = false; }
        else if (e == cv::EVENT_MOUSEMOVE && dragging) {
            viewport.pan_by({ float(x - drag.x), float(y - drag.y) });
            drag = { x, y };
        }
        else if (e == cv::EVENT_MOUSEWHEEL)
            viewport.zoom_at({ float(x), float(y) },
                cv::getMouseWheelDelta(flags) > 0 ? zoom_step : zoom_step_inv);
    }

    Viewport viewport;
    cv::Mat odometry_view;
    cv::Mat image_view;
    bool show_keyframes = true;
    bool follow_mode = true; // rides the current pose until the user drags, then 'f' brings it back

    bool dragging = false;
    cv::Point drag{ 0, 0 };
};
