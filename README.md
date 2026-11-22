# APEX

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![Paper: MDPI Robotics](https://img.shields.io/badge/paper-MDPI%20Robotics-0a5a8c.svg)](https://www.mdpi.com/2218-6581/16/1/1)

**APEX** (Asymptotic Primitive Expansion) is a monocular visual odometry and relocalization framework
for embedded platforms. It detects no keypoints, triangulates nothing, and builds no 3D map. Instead
of regressing ego-motion, it decodes it as a probability-weighted expansion over a fixed, metric
library of planar motion primitives. The mean of the expansion is the motion estimate, so metric
scale comes from the output support rather than from a depth network, a stereo rig, or an IMU; the
variance of the same expansion is a per-estimate uncertainty that weights the pose-graph edges at no
additional cost.

Every frame costs one encoder evaluation, a fixed number of decoder evaluations, and a solve over a
window and a map that are both of fixed size: nothing in the budget depends on the scene's content,
and the estimator's own state never grows with the length of the run. The two example programs
differ only in what they keep around it. [`app/run_kitti_dynamic.cpp`](app/run_kitti_dynamic.cpp)
accumulates the full estimated trajectory to score it against ground truth, so its memory grows with
the sequence and it is meant for evaluation; [`app/run_kitti_static.cpp`](app/run_kitti_static.cpp)
holds only the bounded state the estimator itself carries, a fixed-length window and a constant-size
landmark map, which is what a deployment on an embedded device looks like.

📄 **Paper:** [*APEX: Asymptotic Primitive Expansion for Real-Time Visual Odometry and Relocalization
on the Edge*](https://www.mdpi.com/2218-6581/16/1/1), *Robotics* **2027**, *16*(1), Article 1.
DOI: [10.3390/robotics0004689821](https://doi.org/10.3390/robotics0004689821)

https://github.com/user-attachments/assets/08e11f70-a086-4e38-9196-d7299deb1820

## 🚀 Usage

### Dependencies

- [Eigen 3.4](https://eigen.tuxfamily.org)
- [ncnn](https://github.com/Tencent/ncnn)
- [OpenCV](https://opencv.org)

### Running on KITTI

The trained networks and the motion pattern are in [`model/`](model). Both demos take the same
arguments:

```
run_kitti_dynamic <encoder.param> <encoder.bin> <decoder.param> <decoder.bin> <motion_primitives>
                  <image_dir> [gt_poses.txt [out_poses.txt]] [--skip A:B ...]
```

### Minimal example

```cpp
#include <apex/localization.hpp>

auto& estimator = apex::create_estimator() // backend is chosen at build time: -DAPEX_BACKEND=CPU|GPU
    .scene_encoder("encoder.param", "encoder.bin")
    .pose_decoder("decoder.param", "decoder.bin", "motion_primitives.txt")
    .relocalization(true)            // switch the global graph on
    .global_graph_max_landmarks(128) // landmark budget
    .initialize();                   // validates, then starts the threads

estimator.on_trajectory_changed([](const apex::Trajectory& window) { /* latest poses */ });
estimator.on_keyframe_added([](uint32_t id, const apex::Pose& pose) { /* place a landmark */ });
estimator.on_relocalized([](const apex::Trajectory& keyframes) { /* landmarks moved */ });

apex::Frame frame(width, height);
for (uint32_t id = 0; /* each grayscale frame */; ++id) {
    frame.data = pixels;
    frame.id = id;
    estimator.process(frame);
}
```

Callbacks run on the estimator's worker threads. `process()` keeps a single pending frame: a frame
submitted while the previous one is still waiting replaces it, so when every frame must be processed,
feed the next one from `on_trajectory_changed`, as the demos do.

## 📝 Citation

```bibtex
@article{kuchkin2027apex,
  title   = {{APEX}: Asymptotic Primitive Expansion for Real-Time Visual Odometry and Relocalization on the Edge},
  author  = {Kuchkin, Oleksii and Sazonov, Artem and Lipnickas, Ar{\=u}nas and Cherepanska, Irina and Tsapar, Vitalii},
  journal = {Robotics},
  volume  = {16},
  number  = {1},
  article-number = {1},
  year    = {2027},
  doi     = {10.3390/robotics0004689821},
  url     = {https://www.mdpi.com/2218-6581/16/1/1}
}
```

## ⚖️ License

MIT, see [LICENSE](LICENSE).

## 📌 Status

Research code. The estimator is planar by design: it models motion as a pose in SE(2), which
describes accurately even the SE(3) motion of a platform whose kinematics are dominated by forward
travel, such as a ground vehicle or a fixed-wing UAV. Extending it to SE(3), with a larger primitive
set and a six-dimensional residual, for platforms such as a quadrotor is left to future work.
Questions about adapting the configuration to another platform, issues, and pull requests are
welcome.
