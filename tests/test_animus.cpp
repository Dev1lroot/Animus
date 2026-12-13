// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus' physics engine, as both programs use it: either way up, things fall, rest, roll to a stop, meet in the air.
#include "physics/PhysicsEngine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace animus;

static int failures = 0, checks = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        ++checks;                                                                      \
        if (!(c)) {                                                                    \
            ++failures;                                                                \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
        }                                                                              \
    } while (0)

// a box's or a ball's triangles about its middle
static std::vector<float> box(float h) {
    const float p[8][3] = {{-h, -h, -h}, {h, -h, -h}, {h, h, -h}, {-h, h, -h}, {-h, -h, h}, {h, -h, h}, {h, h, h}, {-h, h, h}};
    const int f[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    std::vector<float> t;
    for (auto& tri : f)
        for (int k : tri) t.insert(t.end(), {p[k][0], p[k][1], p[k][2]});
    return t;
}
static std::vector<float> ball(float r) {
    std::vector<float> t;
    const int N = 16, M = 32;
    auto at = [&](int i, int j) {
        const float th = 3.14159265f * float(i) / N, ph = 6.2831853f * float(j) / M;
        return std::vector<float>{r * std::sin(th) * std::cos(ph), r * std::cos(th), r * std::sin(th) * std::sin(ph)};
    };
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < M; ++j) {
            auto a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
            for (auto* v : {&a, &b, &c, &a, &c, &d}) t.insert(t.end(), v->begin(), v->end());
        }
    return t;
}
static void run(PhysicsEngine& e, double seconds, double& now) {
    for (double t = 0; t < seconds; t += 1.0 / 60) now += 1.0 / 60, e.step(1.0 / 60, now);
}
static PVec at(PhysicsEngine& e, PhysicsEngine::Key k) {
    PPose p;
    e.pose(k, p);
    return p.pos;
}

int main() {
    {   // Y up (Spatia): a box falls by the book and comes to rest on the floor
        PhysicsEngine e;
        e.setFloor(true, 0);
        e.addShape("box", box(0.5f));
        PhysicsEngine::Body b;
        b.shape = "box";
        b.pose.pos = {0, 20, 0};
        b.damping = 0;
        e.setBody(1, b);
        double now = 0;
        run(e, 1.0, now);
        CHECK(std::fabs(at(e, 1).y - (20 - 0.5f * 9.81f)) < 0.3f);
        run(e, 4.0, now);
        CHECK(std::fabs(at(e, 1).y - 0.5f) < 0.03f);
        CHECK(!e.active(1));
        std::vector<PhysicsEngine::Moved> moved;
        e.takeMoved(moved);
        CHECK(moved.size() == 1 && moved[0].resting);
    }
    {   // Z up (Forma): the same, the other way up; the shape found: a sphere rolls, then stops (rolling resistance)
        PhysicsEngine::Settings s;
        s.gravity = {0, 0, -9.81f};
        PhysicsEngine e(s);
        e.setFloor(true, 0);
        e.addShape("ball", ball(0.1f));
        PhysicsEngine::Body b;
        b.shape = "ball";
        b.pose.pos = {0, 0, 0.1f};
        e.setBody(1, b, {3, 0, 0});
        double now = 0;
        run(e, 0.5, now);
        CHECK(at(e, 1).x > 1);
        CHECK(std::fabs(at(e, 1).z - 0.1f) < 0.02f);
        run(e, 10, now);
        const float x = at(e, 1).x;
        run(e, 1, now);
        CHECK(std::fabs(at(e, 1).x - x) < 0.01f);   // (stopped)
        CHECK(x < 12);
    }
    {   // two thrown from either side meet in the air and fly back
        PhysicsEngine e;
        e.addShape("ball", ball(0.1f));
        PhysicsEngine::Body b;
        b.shape = "ball";
        b.bounce = 0.8f;
        b.pose.pos = {-2, 5, 0};
        e.setBody(1, b, {8, 0, 0});
        b.pose.pos = {2, 5, 0};
        e.setBody(2, b, {-8, 0, 0});
        double now = 0;
        run(e, 0.5, now);
        CHECK(e.velocity(1).x < -2 && e.velocity(2).x > 2);
    }
    {   // a kinematic paddle moved from outside hits what is in its way as hard as it moved
        PhysicsEngine e;
        e.setFloor(true, 0);
        e.addShape("box", box(0.1f));
        e.addShape("paddle", box(0.3f));
        PhysicsEngine::Body b;
        b.shape = "box";
        b.pose.pos = {0, 0.1f, 0};
        b.friction = 0.2f;
        e.setBody(1, b);
        PhysicsEngine::Body p;
        p.shape = "paddle";
        p.motion = PhysicsEngine::Motion::Kinematic;
        p.pose.pos = {-1, 0.35f, 0};
        e.setBody(2, p);
        double now = 0;
        run(e, 0.5, now);
        for (int i = 0; i < 30; ++i) {
            PPose to;
            to.pos = {-1 + 4 * float(i + 1) / 60, 0.35f, 0};   // (4 m/s)
            now += 1.0 / 60;
            e.moveTo(2, to, now);
            e.step(1.0 / 60, now);
        }
        CHECK(at(e, 1).x > 0.5f);
    }
    {   // many: a heap of 400 settles, in good time
        PhysicsEngine e;
        e.setFloor(true, 0);
        e.addShape("box", box(0.2f));
        PhysicsEngine::Body b;
        b.shape = "box";
        for (int i = 0; i < 400; ++i) {
            b.pose.pos = {float(i % 10) * 0.45f, 0.3f + float(i / 100) * 0.45f, float((i / 10) % 10) * 0.45f};
            e.setBody(PhysicsEngine::Key(i + 1), b);
        }
        double now = 0;
        const auto t0 = std::chrono::steady_clock::now();
        run(e, 6, now);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 360;
        int asleep = 0;
        for (int i = 0; i < 400; ++i) asleep += !e.active(PhysicsEngine::Key(i + 1));
        std::printf("400 boxes: %.2f ms a step, %d at rest\n", ms, asleep);
        CHECK(ms < 16);
        CHECK(asleep == 400);
    }
    CHECK(std::string(PhysicsEngine::credit()).find("Jolt") != std::string::npos);
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
