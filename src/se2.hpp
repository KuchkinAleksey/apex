#pragma once

#include "apex/localization.hpp"

#include <Eigen/Core>

#include <cmath>
#include <numbers>

namespace apex::se2 {
    inline float wrap(float angle) {
        return std::remainder(angle, 2 * std::numbers::pi_v<float>);
    }

    inline Eigen::Vector3f to_vec(const Pose& p) {
        return { p.translation().x(), p.translation().y(),
                 std::atan2(p.linear()(1, 0), p.linear()(0, 0)) };
    }

    inline Pose to_pose(const Eigen::Vector3f& v) {
        Pose p = Pose::Identity();
        p.linear() = Eigen::Rotation2Df(v[2]).toRotationMatrix();
        p.translation() = Eigen::Vector2f(v[0], v[1]);
        return p;
    }

    inline Eigen::Vector3f compose(const Eigen::Vector3f& a, const Eigen::Vector3f& b) {
        const float ca = std::cos(a[2]);
        const float sa = std::sin(a[2]);
        return { a[0] + ca * b[0] - sa * b[1],
                 a[1] + sa * b[0] + ca * b[1],
                 wrap(a[2] + b[2]) };
    }

    inline Eigen::Vector3f inverse(const Eigen::Vector3f& v) {
        const float c = std::cos(v[2]);
        const float s = std::sin(v[2]);
        return { -(c * v[0] + s * v[1]),
                  -(-s * v[0] + c * v[1]),
                  wrap(-v[2]) };
    }

    // SE(2) adjoint: to_pose(v) * exp(d) * to_pose(v)^-1 == exp(Adj(v) * d)
    //
    // The operator needed to chain two edges. Information is defined on the right perturbation in the
    // measurement's own frame, so chaining D1 = Z1(+)d1 with D2 = Z2(+)d2 gives
    //     dc ~= Adj(Z2^-1) d1 + d2,   S_c = Adj(Z2^-1) S_1 Adj(Z2^-1)^T + S_2
    inline Eigen::Matrix3f adjoint(const Eigen::Vector3f& v) {
        const float c = std::cos(v[2]);
        const float s = std::sin(v[2]);
        Eigen::Matrix3f A = Eigen::Matrix3f::Identity();
        A(0, 0) = c;
        A(0, 1) = -s;
        A(0, 2) = v[1];
        A(1, 0) = s;
        A(1, 1) = c;
        A(1, 2) = -v[0];
        return A;
    }

    // Edge error and its Jacobians
    //
    //   e = t2v(Z^-1 * Xi^-1 * Xj),   A = de/dXi,   B = de/dXj
    // Callers that hold Xi fixed simply ignore A.
    inline void residual(const Eigen::Vector3f& xi, const Eigen::Vector3f& xj,
        const Eigen::Vector3f& z, Eigen::Vector3f& e, Eigen::Matrix3f& A, Eigen::Matrix3f& B) {
        const float ci = std::cos(xi[2]);
        const float si = std::sin(xi[2]);
        const float cz = std::cos(z[2]);
        const float sz = std::sin(z[2]);
        Eigen::Matrix2f Ri;
        Ri << ci, -si, si, ci;
        Eigen::Matrix2f Rz;
        Rz << cz, -sz, sz, cz;
        const Eigen::Matrix2f RiT = Ri.transpose();
        const Eigen::Matrix2f RzT = Rz.transpose();
        const Eigen::Vector2f d = xj.head<2>() - xi.head<2>();

        e.head<2>() = RzT * (RiT * d - z.head<2>());
        e[2] = wrap(xj[2] - xi[2] - z[2]);

        Eigen::Matrix2f dRiT;  // d(Ri^T)/dtheta_i
        dRiT << -si, ci, -ci, -si;
        A.setZero();
        A.topLeftCorner<2, 2>() = -RzT * RiT;
        A.block<2, 1>(0, 2) = RzT * dRiT * d;
        A(2, 2) = -1.0f;

        B.setZero();
        B.topLeftCorner<2, 2>() = RzT * RiT;
        B(2, 2) = 1.0f;
    }
} // namespace apex::se2
