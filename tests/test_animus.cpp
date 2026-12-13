// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus' physics engine, as both programs use it: either way up, things fall, rest, roll to a stop, meet in the air.
#include "physics/PhysicsEngine.h"
#include "render/MeshDraw.h"

#include <chrono>
#include <cmath>
#include <memory>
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
    {   // the mesh builder (render/MeshDraw): a square, red in front, see-through blue behind, green painted at a corner
        Mesh m;
        const Id a = m.addVertexRaw({0, 0, 0}), b = m.addVertexRaw({2, 0, 0}), c = m.addVertexRaw({2, 2, 0}), d = m.addVertexRaw({0, 2, 0});
        for (auto [p, q] : {std::pair{a, b}, {b, c}, {c, d}, {d, a}}) m.addEdgeRaw(p, q);
        const Id f = m.addFaceRaw({a, b, c, d}, {}, Vec3(0, 0, 1));
        std::vector<Material> mats(3);
        mats[0].color = Color(1, 0, 0);
        mats[1].color = Color(0, 0, 1), mats[1].opacity = 0.5f;
        mats[2].color = Color(0, 1, 0);
        mats[0].setTileSize(2, 2);
        mats[0].texture.data = std::make_shared<const std::vector<uint8_t>>(1, uint8_t(0));
        m.faces[f].front.material = 0, m.faces[f].back.material = 1;
        m.vertices[c].paint.push_back({2, 1.0f});
        MeshDrawSource src;
        src.mesh = &m;
        src.materials = &mats;
        const MeshDraw dr = buildMeshDraw(src);
        CHECK(dr.batches.size() == 2 && dr.faceTris.size() == 1 && dr.faceTris[0].second.size() == 18);
        const DrawBatch* face = nullptr;
        const DrawBatch* paint = nullptr;
        for (const DrawBatch& db : dr.batches) (db.paint ? paint : face) = &db;
        CHECK(face && face->transparent && face->phase == 5 && face->verts.size() == 6 && face->texFront && face->matFront == 0);
        CHECK(paint && paint->phase == 4 && paint->matFront == kNone && paint->verts.size() >= 3 && paint->verts.size() % 3 == 0);
        bool frontUp = true, tiled = true, red = true, blueBehind = true;
        for (const DrawVertex& v : face ? face->verts : std::vector<DrawVertex>()) {
            frontUp = frontUp && std::fabs(v.n.z - 1) < 1e-9 && v.face == f && v.vertex != kNone;
            tiled = tiled && std::fabs(std::fabs(v.uvF.x) + std::fabs(v.uvF.y) - (std::fabs(v.p.x) + std::fabs(v.p.y)) / 2) < 1e-9;
            red = red && v.colF.r == 1 && v.colF.g == 0;
            blueBehind = blueBehind && v.colB.b == 1 && std::fabs(v.colB.a - 0.5f) < 1e-6f;
        }
        CHECK(frontUp && tiled && red && blueBehind);
        float most = 0, least = 1;
        for (const DrawVertex& v : paint ? paint->verts : std::vector<DrawVertex>()) most = std::max(most, v.cover), least = std::min(least, v.cover);
        CHECK(most == 1 && least == 0);   // (all of it at the painted corner, none at the others)
        // the heat map: every face its colour, the back flagged as unpainted, no paint over it but its layers'
        src.heat = [](Id, Id vid, Color& col) { return vid == kNone ? (col = Color(0.5f, 0.5f, 0.5f), true) : false; };
        const MeshDraw hd = buildMeshDraw(src);
        bool grey = !hd.batches.empty();
        for (const DrawBatch& db : hd.batches)
            if (!db.paint)
                for (const DrawVertex& v : db.verts) grey = grey && v.colF.r == 0.5f && v.colB.a < 0 && !db.transparent;
        CHECK(grey);
        // a hidden face, or none asked for: nothing
        m.faces[f].hidden = true;
        src.heat = nullptr;
        CHECK(buildMeshDraw(src).batches.empty());
        CHECK(buildMeshDraw(src, {}, {}).batches.empty());
    }
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
