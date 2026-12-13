// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Physics.h"

#include "physics/PhysicsEngine.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace animus {

namespace {

using Key = PhysicsEngine::Key;
constexpr Key MOVER = Key(1) << 32;   // (a collision body moved from outside: this and its number; a physics body: its id + 1)

PVec pv(const Vec3& v) { return {float(v.x), float(v.y), float(v.z)}; }
Vec3 vv(const PVec& v) { return Vec3(v.x, v.y, v.z); }

// an affine transform's inverse (its 3x3 part may scale)
Mat4 inverseAffine(const Mat4& m) {
    const double a = m.at(0, 0), b = m.at(0, 1), c = m.at(0, 2), d = m.at(1, 0), e = m.at(1, 1), f = m.at(1, 2), g = m.at(2, 0), h = m.at(2, 1), k = m.at(2, 2);
    const double A = e * k - f * h, B = f * g - d * k, C = d * h - e * g;
    double det = a * A + b * B + c * C;
    if (std::fabs(det) < 1e-18) det = 1e-18;
    Mat4 r;
    r.at(0, 0) = A / det, r.at(0, 1) = (c * h - b * k) / det, r.at(0, 2) = (b * f - c * e) / det;
    r.at(1, 0) = B / det, r.at(1, 1) = (a * k - c * g) / det, r.at(1, 2) = (c * d - a * f) / det;
    r.at(2, 0) = C / det, r.at(2, 1) = (b * g - a * h) / det, r.at(2, 2) = (a * e - b * d) / det;
    const Vec3 t(m.at(0, 3), m.at(1, 3), m.at(2, 3));
    for (int i = 0; i < 3; ++i) r.at(i, 3) = -(r.at(i, 0) * t.x + r.at(i, 1) * t.y + r.at(i, 2) * t.z);
    return r;
}

// a rotation (and what moves it), or false where it isn't one (it scales or shears)
bool rigid(const Mat4& m, PQuat& q) {
    Vec3 col[3];
    for (int c = 0; c < 3; ++c) col[c] = Vec3(m.at(0, c), m.at(1, c), m.at(2, c));
    for (int c = 0; c < 3; ++c)
        if (std::fabs(col[c].length() - 1) > 1e-4) return false;
    if (std::fabs(col[0].dot(col[1])) > 1e-4 || std::fabs(col[1].dot(col[2])) > 1e-4 || std::fabs(col[0].dot(col[2])) > 1e-4) return false;
    const double m00 = m.at(0, 0), m11 = m.at(1, 1), m22 = m.at(2, 2), tr = m00 + m11 + m22;
    double w, x, y, z;
    if (tr > 0) {
        const double s = std::sqrt(tr + 1) * 2;
        w = s / 4, x = (m.at(2, 1) - m.at(1, 2)) / s, y = (m.at(0, 2) - m.at(2, 0)) / s, z = (m.at(1, 0) - m.at(0, 1)) / s;
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1 + m00 - m11 - m22) * 2;
        w = (m.at(2, 1) - m.at(1, 2)) / s, x = s / 4, y = (m.at(0, 1) + m.at(1, 0)) / s, z = (m.at(0, 2) + m.at(2, 0)) / s;
    } else if (m11 > m22) {
        const double s = std::sqrt(1 + m11 - m00 - m22) * 2;
        w = (m.at(0, 2) - m.at(2, 0)) / s, x = (m.at(0, 1) + m.at(1, 0)) / s, y = s / 4, z = (m.at(1, 2) + m.at(2, 1)) / s;
    } else {
        const double s = std::sqrt(1 + m22 - m00 - m11) * 2;
        w = (m.at(1, 0) - m.at(0, 1)) / s, x = (m.at(0, 2) + m.at(2, 0)) / s, y = (m.at(1, 2) + m.at(2, 1)) / s, z = s / 4;
    }
    q = {float(x), float(y), float(z), float(w)};
    return true;
}

bool same(const Mat4& a, const Mat4& b) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            if (std::fabs(a.at(r, c) - b.at(r, c)) > 1e-9) return false;
    return true;
}

// its triangles, less an origin, as the engine takes them
std::vector<float> trianglesOf(const CollisionWorld& world, const std::vector<int>& cols, const Vec3& origin) {
    std::vector<float> out;
    for (int c : cols) {
        if (c < 0 || c >= world.bodyCount()) continue;
        for (const CollisionWorld::Tri& T : world.bodyTriangles(c))
            for (const Vec3* p : {&T.a, &T.b, &T.c}) {
                const Vec3 q = *p - origin;
                out.insert(out.end(), {float(q.x), float(q.y), float(q.z)});
            }
    }
    return out;
}

PhysicsEngine::Settings zUp() {
    PhysicsEngine::Settings s;
    s.gravity = {0, 0, -9.81f};
    s.threads = 2;   // (an editor's game: a few bodies; the rest of the machine draws)
    return s;
}

} // namespace

PhysicsWorld::PhysicsWorld() : engine_(std::make_unique<PhysicsEngine>(zUp())) {}
PhysicsWorld::~PhysicsWorld() = default;
PhysicsWorld::PhysicsWorld(PhysicsWorld&&) noexcept = default;
PhysicsWorld& PhysicsWorld::operator=(PhysicsWorld&&) noexcept = default;

int PhysicsWorld::addBody(const PhysicsParams& params, const std::vector<int>& cols, const CollisionWorld& world) {
    Body b;
    b.cols = cols;
    b.mass = std::max(params.mass, 1e-3);
    // its centre: of its surface area (where it is made, and what transform() turns about)
    Vec3 sum;
    double area = 0;
    for (int c : cols) {
        if (c < 0 || c >= world.bodyCount()) continue;
        for (const CollisionWorld::Tri& T : world.bodyTriangles(c)) {
            const double A = (T.b - T.a).cross(T.c - T.a).length() * 0.5;
            sum += (T.a + T.b + T.c) * (A / 3);
            area += A;
        }
    }
    b.com0 = area > 0 ? sum / area : Vec3();
    const int id = (int)bodies_.size();
    if ((int)colOwner_.size() < world.bodyCount()) colOwner_.resize(world.bodyCount(), -1);
    for (int c : cols) {
        if (c < 0 || c >= world.bodyCount()) continue;
        colOwner_[c] = id;
        engine_->removeBody(MOVER | Key(c));   // (no longer moved from outside: it moves itself)
        if (c < (int)movers_.size()) movers_[c] = Mover();
    }
    const std::string shape = "b" + std::to_string(id);
    engine_->addShape(shape, trianglesOf(world, cols, b.com0));
    PhysicsEngine::Body pb;
    pb.shape = shape;
    pb.pose.pos = pv(b.com0);
    pb.motion = PhysicsEngine::Motion::Dynamic;
    pb.mass = float(b.mass);
    pb.friction = float(std::clamp(params.friction, 0.0, 2.0));
    pb.bounce = float(std::clamp(params.bounce, 0.0, 1.0));
    pb.damping = 0;
    engine_->setBody(Key(id) + 1, pb);
    bodies_.push_back(std::move(b));
    return id;
}

void PhysicsWorld::sync(const CollisionWorld& world) {
    // what never moves, and the ground below everything
    if (staticVersion_ != world.staticVersion()) {
        staticVersion_ = world.staticVersion();
        std::vector<float> tris;
        tris.reserve(world.triangles().size() * 9);
        for (const CollisionWorld::Tri& T : world.triangles())
            for (const Vec3* p : {&T.a, &T.b, &T.c}) tris.insert(tris.end(), {float(p->x), float(p->y), float(p->z)});
        engine_->setStatic(tris);
        engine_->setFloor(true, float(world.floorZ()));
    }
    // what is moved from outside: where it is now
    if ((int)colOwner_.size() < world.bodyCount()) colOwner_.resize(world.bodyCount(), -1);
    if ((int)movers_.size() < world.bodyCount()) movers_.resize(world.bodyCount());
    for (int c = 0; c < world.bodyCount(); ++c) {
        if (colOwner_[c] >= 0) continue;
        Mover& m = movers_[c];
        const Mat4& xf = world.bodyTransform(c);
        const Key key = MOVER | Key(c);
        PQuat q;
        // made again where its mesh changed, or where it no longer only moves (it grew, shrank)
        const bool remake = !m.known || m.version != world.bodyVersion(c) || !rigid(xf * m.madeInv, q);
        if (remake) {
            m.known = true;
            m.version = world.bodyVersion(c);
            m.made = xf, m.madeInv = inverseAffine(xf), m.last = xf;
            Vec3 mn, mx;
            world.bodyBounds(c, mn, mx);
            m.c0 = world.bodyTriangles(c).empty() ? Vec3() : (mn + mx) * 0.5;
            engine_->removeShape("m" + std::to_string(c) + "." + std::to_string(m.generation));
            const std::string shape = "m" + std::to_string(c) + "." + std::to_string(++m.generation);
            engine_->addShape(shape, trianglesOf(world, {c}, m.c0));
            PhysicsEngine::Body pb;
            pb.shape = shape;
            pb.pose.pos = pv(m.c0);
            pb.motion = PhysicsEngine::Motion::Kinematic;
            pb.friction = 0.6f;
            pb.bounce = 0.1f;
            engine_->setBody(key, pb);
            continue;
        }
        if (same(xf, m.last)) continue;
        m.last = xf;
        PPose p;
        p.pos = pv((xf * m.madeInv).transformPoint(m.c0));
        p.rot = q;
        engine_->moveTo(key, p, now_);
    }
}

void PhysicsWorld::step(double seconds, CollisionWorld& world, const std::function<void(int)>& moved) {
    if (bodies_.empty() || !(seconds > 0)) return;
    sync(world);
    now_ += std::min(seconds, 0.25);
    engine_->step(seconds, now_);
    std::vector<PhysicsEngine::Moved> out;
    engine_->takeMoved(out);
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    for (const PhysicsEngine::Moved& m : out)
        if (m.key >= 1 && m.key <= Key(bodies_.size())) moved(int(m.key - 1));
}

Mat4 PhysicsWorld::transform(int i) const {
    PPose p;
    if (!engine_->pose(Key(i) + 1, p)) return Mat4();
    // where it is, turned as it is, about where its centre was
    const double x = p.rot.x, y = p.rot.y, z = p.rot.z, w = p.rot.w;
    Mat4 m;
    m.at(0, 0) = 1 - 2 * (y * y + z * z), m.at(0, 1) = 2 * (x * y - z * w), m.at(0, 2) = 2 * (x * z + y * w);
    m.at(1, 0) = 2 * (x * y + z * w), m.at(1, 1) = 1 - 2 * (x * x + z * z), m.at(1, 2) = 2 * (y * z - x * w);
    m.at(2, 0) = 2 * (x * z - y * w), m.at(2, 1) = 2 * (y * z + x * w), m.at(2, 2) = 1 - 2 * (x * x + y * y);
    const Vec3 c = bodies_[i].com0, at = vv(p.pos);
    for (int r = 0; r < 3; ++r) m.at(r, 3) = at[r] - (m.at(r, 0) * c.x + m.at(r, 1) * c.y + m.at(r, 2) * c.z);
    return m;
}

bool PhysicsWorld::asleep(int body) const { return !engine_->active(Key(body) + 1); }
void PhysicsWorld::wakeAll() { engine_->wakeAll(); }
Vec3 PhysicsWorld::velocity(int body) const { return vv(engine_->velocity(Key(body) + 1)); }
Vec3 PhysicsWorld::centre(int body) const { return vv(engine_->centre(Key(body) + 1)); }

void PhysicsWorld::applyImpulse(int body, const Vec3& impulse, const Vec3& at) {
    if (body < 0 || body >= count()) return;
    engine_->impulse(Key(body) + 1, pv(impulse), pv(at));
}

} // namespace animus
