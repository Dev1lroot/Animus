// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus - the physics engine, on Jolt Physics (Jorrit Rouwe and contributors, MIT licence).
#include "PhysicsEngine.h"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace animus {

namespace {

using namespace JPH;

// ---- layers: only what moves on its own meets anything ----
namespace OL {
constexpr ObjectLayer FIXED = 0, DYNAMIC = 1, KINEMATIC = 2, PLAYER = 3;
}
namespace BL {
constexpr BroadPhaseLayer NON_MOVING(0), MOVING(1);
}

class PairFilter final : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override { return a == OL::DYNAMIC || b == OL::DYNAMIC; }
};
class BroadLayers final : public BroadPhaseLayerInterface {
public:
    uint GetNumBroadPhaseLayers() const override { return 2; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override { return l == OL::FIXED ? BL::NON_MOVING : BL::MOVING; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override { return l == BL::NON_MOVING ? "NON_MOVING" : "MOVING"; }
#endif
};
class BroadFilter final : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer l, BroadPhaseLayer b) const override { return l == OL::DYNAMIC || b == BL::MOVING; }
};

Vec3 J(PVec v) { return Vec3(v.x, v.y, v.z); }
JPH::Quat J(const PQuat& q) {
    JPH::Quat r(q.x, q.y, q.z, q.w);
    const float n = r.Length();
    return n > 1e-6f && std::isfinite(n) ? r / n : JPH::Quat::sIdentity();
}
PVec P(Vec3 v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
PQuat P(JPH::Quat q) { return {q.GetX(), q.GetY(), q.GetZ(), q.GetW()}; }
bool finite(PVec v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

void once() {   // (Jolt's own: its allocator, its factory, its shapes' collision functions; once a process)
    static std::once_flag f;
    std::call_once(f, [] {
        RegisterDefaultAllocator();
        Factory::sInstance = new Factory();
        RegisterTypes();
    });
}

RefConst<Shape> made(const ShapeSettings& s) {
    ShapeSettings::ShapeResult r = s.Create();
    return r.HasError() ? nullptr : r.Get();
}

RefConst<Shape> meshOf(const std::vector<float>& tris) {
    TriangleList tl;
    tl.reserve(tris.size() / 9);
    for (size_t i = 0; i + 8 < tris.size(); i += 9)
        tl.push_back(Triangle(Float3(tris[i], tris[i + 1], tris[i + 2]), Float3(tris[i + 3], tris[i + 4], tris[i + 5]), Float3(tris[i + 6], tris[i + 7], tris[i + 8])));
    if (tl.empty()) return nullptr;
    MeshShapeSettings ms(tl);
    ms.SetEmbedded();
    return made(ms);
}

// ---- a shape's two forms: one to move (a sphere, a box, or a hull of its points), one fixed (its triangles) ----
struct ShapeSet {
    RefConst<Shape> moving, fixed;
};
// at most this many points, each the farthest along one of as many ways round (a hull can have 256 at most)
std::vector<Vec3> extremes(const std::vector<Vec3>& pts, int ways) {
    std::vector<Vec3> dirs;
    for (Vec3 a : {Vec3::sAxisX(), Vec3::sAxisY(), Vec3::sAxisZ()}) dirs.push_back(a), dirs.push_back(-a);
    const float golden = 3.14159265f * (3 - std::sqrt(5.0f));
    for (int i = 0; i < ways; ++i) {   // (a Fibonacci sphere: evenly round)
        const float y = 1 - 2 * (float(i) + 0.5f) / float(ways), r = std::sqrt(std::max(0.0f, 1 - y * y)), t = golden * float(i);
        dirs.push_back(Vec3(r * std::cos(t), y, r * std::sin(t)));
    }
    std::vector<size_t> best(dirs.size(), 0);
    std::vector<float> far(dirs.size(), -1e30f);
    for (size_t i = 0; i < pts.size(); ++i)
        for (size_t k = 0; k < dirs.size(); ++k)
            if (const float d = pts[i].Dot(dirs[k]); d > far[k]) far[k] = d, best[k] = i;
    std::sort(best.begin(), best.end());
    best.erase(std::unique(best.begin(), best.end()), best.end());
    std::vector<Vec3> out;
    for (size_t i : best) out.push_back(pts[i]);
    return out;
}

ShapeSet buildShapes(const std::vector<float>& tris, size_t maxMeshTris) {
    ShapeSet out;
    std::vector<Vec3> pts;
    pts.reserve(tris.size() / 3);
    for (size_t i = 0; i + 2 < tris.size(); i += 3)
        if (std::isfinite(tris[i]) && std::isfinite(tris[i + 1]) && std::isfinite(tris[i + 2])) pts.push_back(Vec3(tris[i], tris[i + 1], tris[i + 2]));
    Vec3 lo = Vec3::sReplicate(1e30f), hi = Vec3::sReplicate(-1e30f);
    for (Vec3 p : pts) lo = Vec3::sMin(lo, p), hi = Vec3::sMax(hi, p);
    if (pts.empty()) lo = Vec3::sReplicate(-0.05f), hi = Vec3::sReplicate(0.05f);
    const Vec3 c = (lo + hi) * 0.5f, ext = hi - lo;
    const float minExt = ext.ReduceMin(), maxExt = ext.ReduceMax();
    const Vec3 halfBox = Vec3::sMax(ext * 0.5f, Vec3::sReplicate(0.005f));
    RefConst<Shape> hull;
    if (minExt > 0.002f && pts.size() >= 4) {
        std::vector<Vec3> use = pts.size() <= 256 ? pts : extremes(pts, 240);
        ConvexHullShapeSettings hs(use.data(), int(use.size()), std::min(0.02f, 0.1f * minExt));
        hs.SetEmbedded();
        hull = made(hs);
        if (!hull && use.size() > 120) {   // (too many on the hull: fewer)
            use = extremes(pts, 120);
            ConvexHullShapeSettings hs2(use.data(), int(use.size()), std::min(0.02f, 0.1f * minExt));
            hs2.SetEmbedded();
            hull = made(hs2);
        }
    }
    // a sphere where it is one (a ball rolls true): its points round about its middle, as wide every way, and its
    // hull as full as a ball (a cube's corners are round about its middle too, but its hull is a third of the ball's)
    if (hull && minExt > 0.95f * maxExt) {
        float mean = 0;
        for (Vec3 p : pts) mean += (p - c).Length();
        mean /= float(pts.size());
        bool round = mean > 1e-3f;
        for (size_t i = 0; i < pts.size() && round; ++i) round = std::fabs((pts[i] - c).Length() - mean) < 0.04f * mean;
        if (round && hull->GetVolume() > 0.85f * 4.18879f * mean * mean * mean)
            out.moving = new RotatedTranslatedShape(c, JPH::Quat::sIdentity(), new SphereShape(mean));
    }
    // a box where it is one (its hull fills its box): a box's faces are flatter to rest on; else the hull
    if (!out.moving && hull && hull->GetVolume() < 0.985f * ext.GetX() * ext.GetY() * ext.GetZ()) out.moving = hull;
    if (!out.moving)   // (a box, or flat: a board)
        out.moving = new RotatedTranslatedShape(c, JPH::Quat::sIdentity(), new BoxShape(halfBox, std::min(0.05f, 0.1f * halfBox.ReduceMin())));
    if (tris.size() / 9 <= maxMeshTris) out.fixed = meshOf(tris);
    if (!out.fixed) out.fixed = out.moving;
    return out;
}

// how two meet: against what doesn't move, the moving one's friction; between two that move, both; the bouncier's bounce
float combineFriction(const JPH::Body& a, const SubShapeID&, const JPH::Body& b, const SubShapeID&) {
    if (a.IsDynamic() && b.IsDynamic()) return std::sqrt(a.GetFriction() * b.GetFriction());
    return a.IsDynamic() ? a.GetFriction() : b.GetFriction();
}
float combineBounce(const JPH::Body& a, const SubShapeID&, const JPH::Body& b, const SubShapeID&) { return std::max(a.GetRestitution(), b.GetRestitution()); }

} // namespace

struct PhysicsEngine::Impl : ContactListener {
    Settings settings;
    Vec3 up = Vec3::sAxisY();
    std::unique_ptr<TempAllocatorImpl> temp;
    std::unique_ptr<JobSystemThreadPool> jobs;
    BroadLayers broadLayers;
    BroadFilter broadFilter;
    PairFilter pairFilter;
    PhysicsSystem system;
    double acc = 0, stepNow = 0;
    BodyInterface& bi() { return system.GetBodyInterface(); }

    std::map<std::string, ShapeSet> shapes;
    BodyID statics, floor;
    std::vector<Water> water;

    struct Kin {
        RVec3 target;
        JPH::Quat rot = JPH::Quat::sIdentity();
        double lastAt = -1, interval = 1.0 / 60;
        bool still = true;
    };
    struct Rec {
        BodyID id;
        PhysicsEngine::Body b;
        float buoyancy = 1, roll = 0;
        bool wasActive = false;
        PPose home;
        Kin kin;
        uint32_t ignoreGroup = 0;
        double ignoreUntil = 0;
    };
    std::unordered_map<Key, Rec> recs;
    std::unordered_map<uint64, Key> keyOf;   // (a body's user data: its key)
    std::unordered_map<Key, Moved> moved;

    // the step each body last touched something in (by its index; written from the physics' threads)
    std::unique_ptr<std::atomic<uint32_t>[]> touched{new std::atomic<uint32_t>[65536]()};
    uint32_t stepNo = 1;

    void remove(BodyID& id) {
        if (id.IsInvalid()) return;
        bi().RemoveBody(id);
        bi().DestroyBody(id);
        id = BodyID();
    }
    const Rec* recOf(const JPH::Body& b) const {
        auto it = recs.find(Key(b.GetUserData()));
        return it == recs.end() || it->second.id != b.GetID() ? nullptr : &it->second;
    }

    // a thrown body and the bodies of the group it ignores for now: no contact
    ValidateResult OnContactValidate(const JPH::Body& a, const JPH::Body& b, RVec3Arg, const CollideShapeResult&) override {
        auto ignores = [&](const JPH::Body& x, const JPH::Body& y) {   // (read only while the world steps)
            const Rec* rx = recOf(x);
            const Rec* ry = recOf(y);
            return rx && ry && rx->ignoreGroup && rx->ignoreGroup == ry->b.group && stepNow < rx->ignoreUntil;
        };
        return ignores(a, b) || ignores(b, a) ? ValidateResult::RejectAllContactsForThisBodyPair : ValidateResult::AcceptAllContactsForThisBodyPair;
    }
    void touch(const JPH::Body& a, const JPH::Body& b) {
        for (const JPH::Body* x : {&a, &b})
            if (x->IsDynamic()) touched[x->GetID().GetIndex() & 0xffff].store(stepNo, std::memory_order_relaxed);
    }
    void OnContactAdded(const JPH::Body& a, const JPH::Body& b, const ContactManifold&, ContactSettings&) override { touch(a, b); }
    void OnContactPersisted(const JPH::Body& a, const JPH::Body& b, const ContactManifold&, ContactSettings&) override { touch(a, b); }

    static void kinematicMass(BodyCreationSettings& s) {   // (a mesh has no mass of its own: one given)
        s.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
        s.mMassPropertiesOverride.mMass = 1;
        s.mMassPropertiesOverride.mInertia = Mat44::sIdentity();
    }
    void setTarget(Rec& r, RVec3 p, JPH::Quat q, double now) {
        Kin& k = r.kin;
        // (after a pause, or the first time: there in a step; else over the time since it was last put)
        k.interval = k.lastAt < 0 || now - k.lastAt > 0.25 ? settings.step : std::max(now - k.lastAt, settings.step);
        k.lastAt = now, k.target = p, k.rot = q, k.still = false;
    }
};

PhysicsEngine::PhysicsEngine() : PhysicsEngine(Settings()) {}

PhysicsEngine::PhysicsEngine(const Settings& s) : d_(std::make_unique<Impl>()) {
    once();
    d_->settings = s;
    d_->settings.step = std::clamp(s.step, 1.0 / 1000, 0.1);
    const Vec3 g = J(s.gravity);
    d_->up = g.LengthSq() > 1e-12f ? -g.Normalized() : Vec3::sAxisY();
    const int threads = s.threads < 0 ? int(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 4u)) : std::max(1, s.threads);
    d_->temp = std::make_unique<TempAllocatorImpl>(16u << 20);
    d_->jobs = std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers, threads);
    d_->system.Init(65536, 0, 65536, 20480, d_->broadLayers, d_->broadFilter, d_->pairFilter);
    d_->system.SetContactListener(d_.get());
    d_->system.SetGravity(g);
    d_->system.SetCombineFriction(combineFriction);
    d_->system.SetCombineRestitution(combineBounce);
    PhysicsSettings ps;
    ps.mPenetrationSlop = 0.005f;   // (resting where it rests: a ball on a green, not sunk into it)
    d_->system.SetPhysicsSettings(ps);
}

PhysicsEngine::~PhysicsEngine() {
    if (!d_) return;
    for (auto& [k, r] : d_->recs) d_->remove(r.id);
    d_->remove(d_->statics), d_->remove(d_->floor);
}

const PhysicsEngine::Settings& PhysicsEngine::settings() const { return d_->settings; }

bool PhysicsEngine::hasShape(const std::string& name) const { return d_->shapes.count(name) != 0; }
void PhysicsEngine::addShape(const std::string& name, const std::vector<float>& tris) { d_->shapes[name] = buildShapes(tris, d_->settings.maxMeshTriangles); }
void PhysicsEngine::removeShape(const std::string& name) { d_->shapes.erase(name); }

void PhysicsEngine::setStatic(const std::vector<float>& tris) {
    d_->remove(d_->statics);
    if (RefConst<Shape> shape = meshOf(tris)) {
        BodyCreationSettings s(shape, RVec3::sZero(), JPH::Quat::sIdentity(), EMotionType::Static, OL::FIXED);
        s.mFriction = 0.6f, s.mUserData = ~uint64(0);
        d_->statics = d_->bi().CreateAndAddBody(s, EActivation::DontActivate);
    }
    d_->system.OptimizeBroadPhase();
    wakeAll();   // (onto the new floors)
}

void PhysicsEngine::setFloor(bool on, float height) {
    d_->remove(d_->floor);
    if (!on) return;
    // (as good as without end: 4 km each way, a metre thick, its top at this height along up)
    const Vec3 u = d_->up, a = u.Abs();
    const int axis = a.GetX() >= a.GetY() && a.GetX() >= a.GetZ() ? 0 : a.GetY() >= a.GetZ() ? 1 : 2;
    Vec3 half = Vec3::sReplicate(2000);
    half.SetComponent(axis, 0.5f);
    BodyCreationSettings s(new BoxShape(half), RVec3(u * (height - 0.5f)), JPH::Quat::sIdentity(), EMotionType::Static, OL::FIXED);
    s.mFriction = 0.6f, s.mUserData = ~uint64(0);
    d_->floor = d_->bi().CreateAndAddBody(s, EActivation::DontActivate);
    wakeAll();
}

void PhysicsEngine::setWater(std::vector<Water> water) { d_->water = std::move(water); }

void PhysicsEngine::setBody(Key key, const Body& b, PVec vel, PVec spin) {
    if (!finite(b.pose.pos) || !finite(vel) || !finite(spin)) return;
    Impl::Rec& r = d_->recs[key];
    const RVec3 pos = RVec3(J(b.pose.pos));
    const JPH::Quat rot = J(b.pose.rot);
    const Body& o = r.b;
    const bool same = !r.id.IsInvalid() && o.shape == b.shape && o.radius == b.radius && o.half == b.half && o.scale == b.scale &&
                      o.motion == b.motion && o.layer == b.layer && o.exact == b.exact && o.mass == b.mass && o.friction == b.friction &&
                      o.bounce == b.bounce && o.damping == b.damping && o.group == b.group;
    if (b.motion == Motion::Dynamic) r.home = b.pose;
    if (same) {   // (only moved: where it is now, how fast)
        r.b.pose = b.pose;
        if (b.motion == Motion::Dynamic) {
            d_->bi().SetPositionAndRotation(r.id, pos, rot, EActivation::Activate);
            d_->bi().SetLinearAndAngularVelocity(r.id, J(vel), J(spin));
        } else d_->bi().SetPositionAndRotation(r.id, pos, rot, b.motion == Motion::Fixed ? EActivation::DontActivate : EActivation::Activate);
        if (b.motion == Motion::Kinematic) r.kin = Impl::Kin(), r.kin.target = pos, r.kin.rot = rot;
        return;
    }
    if (!r.id.IsInvalid()) d_->keyOf.erase(r.id.GetIndexAndSequenceNumber());
    d_->remove(r.id);
    r.b = b, r.wasActive = false, r.kin = Impl::Kin(), r.kin.target = pos, r.kin.rot = rot;
    RefConst<Shape> shape;
    if (b.shape.empty()) {
        const float rad = std::max(0.005f, b.radius);
        if (b.half > 0)   // (a capsule standing along up)
            shape = new RotatedTranslatedShape(Vec3::sZero(), JPH::Quat::sFromTo(Vec3::sAxisY(), d_->up), new CapsuleShape(b.half, rad));
        else shape = new SphereShape(rad);
    } else {
        auto sh = d_->shapes.find(b.shape);
        if (sh == d_->shapes.end()) return;
        shape = b.motion != Motion::Dynamic && b.exact ? sh->second.fixed : sh->second.moving;
    }
    const float scale = std::clamp(b.scale, 0.01f, 100.0f);
    if (std::fabs(scale - 1) > 1e-5f) shape = new ScaledShape(shape, Vec3::sReplicate(scale));
    const EMotionType motion = b.motion == Motion::Fixed ? EMotionType::Static : b.motion == Motion::Kinematic ? EMotionType::Kinematic : EMotionType::Dynamic;
    const ObjectLayer layer = b.layer == Layer::Player ? OL::PLAYER
                              : b.motion == Motion::Fixed ? OL::FIXED
                              : b.motion == Motion::Kinematic ? OL::KINEMATIC
                                                              : OL::DYNAMIC;
    BodyCreationSettings s(shape, pos, rot, b.layer == Layer::Player && motion == EMotionType::Static ? EMotionType::Kinematic : motion, layer);
    s.mUserData = key;
    s.mFriction = std::clamp(b.friction, 0.0f, 2.0f);
    s.mRestitution = std::clamp(b.bounce, 0.0f, 1.0f);
    s.mMotionQuality = EMotionQuality::LinearCast;   // (a fast small one, a golf ball, doesn't pass through what it meets)
    if (motion == EMotionType::Dynamic) {
        s.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        s.mMassPropertiesOverride.mMass = std::clamp(b.mass, 0.01f, 10000.0f);
        s.mLinearVelocity = J(vel), s.mAngularVelocity = J(spin);
        s.mLinearDamping = std::clamp(b.damping, 0.0f, 10.0f), s.mAngularDamping = 0.1f;
        s.mMaxLinearVelocity = 100;
        // (as heavy as water for its size floats level, lighter floats higher, heavier sinks)
        r.buoyancy = std::clamp(1000 * std::max(shape->GetVolume(), 1e-6f) / s.mMassPropertiesOverride.mMass, 0.0f, 2.0f);
        // rolling resistance: rolled across a floor it slows by about 0.4 + 1.2 x its friction m/s^2 (a ball on a
        // green, 1 m/s^2), whatever its size
        const float radius = std::max(0.01f, shape->GetLocalBounds().GetExtent().ReduceMax());
        r.roll = d_->settings.rolling ? (0.4f + 1.2f * std::min(1.0f, s.mFriction)) / radius : 0;
    } else if (motion == EMotionType::Kinematic || s.mMotionType == EMotionType::Kinematic) Impl::kinematicMass(s);
    r.id = d_->bi().CreateAndAddBody(s, motion == EMotionType::Static ? EActivation::DontActivate : EActivation::Activate);
}

void PhysicsEngine::removeBody(Key key) {
    auto it = d_->recs.find(key);
    if (it == d_->recs.end()) return;
    d_->remove(it->second.id);
    d_->recs.erase(it);
    d_->moved.erase(key);
}

bool PhysicsEngine::hasBody(Key key) const {
    auto it = d_->recs.find(key);
    return it != d_->recs.end() && !it->second.id.IsInvalid();
}

void PhysicsEngine::moveTo(Key key, const PPose& p, double now) {
    auto it = d_->recs.find(key);
    if (it == d_->recs.end() || it->second.id.IsInvalid() || !finite(p.pos)) return;
    it->second.b.pose = p;
    d_->setTarget(it->second, RVec3(J(p.pos)), J(p.rot), now);
}

void PhysicsEngine::ignoreFor(Key key, uint32_t group, double until) {
    auto it = d_->recs.find(key);
    if (it != d_->recs.end()) it->second.ignoreGroup = group, it->second.ignoreUntil = until;
}

void PhysicsEngine::impulse(Key key, PVec j, PVec at) {
    auto it = d_->recs.find(key);
    if (it == d_->recs.end() || it->second.id.IsInvalid() || !finite(j) || !finite(at)) return;
    d_->bi().AddImpulse(it->second.id, J(j), RVec3(J(at)));
}

void PhysicsEngine::wakeAll() {
    for (auto& [k, r] : d_->recs)
        if (!r.id.IsInvalid() && r.b.motion == Motion::Dynamic) d_->bi().ActivateBody(r.id);
}

bool PhysicsEngine::active(Key key) const {
    auto it = d_->recs.find(key);
    return it != d_->recs.end() && !it->second.id.IsInvalid() && d_->bi().IsActive(it->second.id);
}

bool PhysicsEngine::pose(Key key, PPose& out) const {
    auto it = d_->recs.find(key);
    if (it == d_->recs.end() || it->second.id.IsInvalid()) return false;
    RVec3 p;
    JPH::Quat q;
    d_->bi().GetPositionAndRotation(it->second.id, p, q);
    out.pos = P(Vec3(p)), out.rot = P(q);
    return true;
}

PVec PhysicsEngine::velocity(Key key) const {
    auto it = d_->recs.find(key);
    return it == d_->recs.end() || it->second.id.IsInvalid() ? PVec{} : P(d_->bi().GetLinearVelocity(it->second.id));
}

PVec PhysicsEngine::centre(Key key) const {
    auto it = d_->recs.find(key);
    return it == d_->recs.end() || it->second.id.IsInvalid() ? PVec{} : P(Vec3(d_->bi().GetCenterOfMassPosition(it->second.id)));
}

void PhysicsEngine::step(double dt, double now) {
    if (!(dt > 0)) return;
    const double STEP = d_->settings.step;
    d_->acc += std::min(dt, 0.25);
    int n = 0;
    BodyInterface& bi = d_->bi();
    const Vec3 up = d_->up;
    while (d_->acc >= STEP && n < d_->settings.maxSteps) {
        d_->acc -= STEP, ++n;
        d_->stepNow = now;
        // what is moved from outside: towards where it was put, over the time that took
        for (auto& [key, r] : d_->recs) {
            Impl::Kin& k = r.kin;
            if (r.b.motion == Motion::Dynamic || r.id.IsInvalid() || k.still || k.lastAt < 0) continue;
            RVec3 p;
            JPH::Quat q;
            bi.GetPositionAndRotation(r.id, p, q);
            const float f = float(std::min(1.0, STEP / k.interval));
            const RVec3 to = p + (k.target - p) * f;
            JPH::Quat turn = q.Dot(k.rot) < 0 ? -k.rot : k.rot;
            turn = q.SLERP(turn, f).Normalized();
            bi.MoveKinematic(r.id, to, turn, float(STEP));
            if ((k.target - to).LengthSq() < 1e-10f && std::fabs(std::fabs(turn.Dot(k.rot)) - 1) < 1e-7f && (to - p).LengthSq() < 1e-10f) k.still = true;
        }
        // what moves on its own: in water it floats (or sinks), slowed; touching something its spin goes steadily
        // (rolling resistance); fallen out of the world, back where it was put
        for (auto& [key, r] : d_->recs) {
            if (r.b.motion != Motion::Dynamic || r.id.IsInvalid() || !bi.IsActive(r.id)) continue;
            BodyLockWrite lock(d_->system.GetBodyLockInterface(), r.id);
            if (!lock.Succeeded()) continue;
            JPH::Body& b = lock.GetBody();
            if (r.roll > 0 && d_->touched[r.id.GetIndex() & 0xffff].load(std::memory_order_relaxed) + 1 >= d_->stepNo) {
                const Vec3 w = b.GetAngularVelocity();
                const float len = w.Length(), less = r.roll * float(STEP);
                b.SetAngularVelocity(len > less ? w * ((len - less) / len) : Vec3::sZero());
            }
            const AABox bb = b.GetWorldSpaceBounds();
            if (up.Dot(bb.GetCenter()) < -d_->settings.fallLimit) {
                b.SetLinearVelocity(Vec3::sZero()), b.SetAngularVelocity(Vec3::sZero());
                d_->system.GetBodyInterfaceNoLock().SetPositionAndRotation(r.id, RVec3(J(r.home.pos)), J(r.home.rot), EActivation::Activate);
                continue;
            }
            const Vec3 bottom = bb.GetCenter() - up * (std::fabs(up.Dot(bb.GetExtent())));
            for (const Water& w : d_->water) {
                if (bb.mMax.GetX() < w.min.x || bb.mMin.GetX() > w.max.x || bb.mMax.GetY() < w.min.y || bb.mMin.GetY() > w.max.y ||
                    bb.mMax.GetZ() < w.min.z || bb.mMin.GetZ() > w.max.z || !w.surface)
                    continue;
                const float top = w.surface(P(bottom));
                if (!std::isfinite(top) || up.Dot(bottom) > top) continue;
                const Vec3 surface = bottom + up * (top - up.Dot(bottom));
                b.ApplyBuoyancyImpulse(RVec3(surface), up, r.buoyancy, 0.6f, 0.15f, Vec3::sZero(), d_->system.GetGravity(), float(STEP));
                break;
            }
        }
        d_->system.Update(float(STEP), 1, d_->temp.get(), d_->jobs.get());
        ++d_->stepNo;
        for (auto& [key, r] : d_->recs) {   // (where it was put: reached; from now on it stands, until put again)
            Impl::Kin& k = r.kin;
            if (r.b.motion != Motion::Dynamic && !r.id.IsInvalid() && !k.still && k.lastAt >= 0 && now - k.lastAt > k.interval + STEP)
                k.target = bi.GetPosition(r.id), k.rot = bi.GetRotation(r.id);
        }
    }
    if (n == d_->settings.maxSteps) d_->acc = 0;   // (behind: the rest let go)
    if (n == 0) return;
    for (auto& [key, r] : d_->recs) {
        if (r.b.motion != Motion::Dynamic || r.id.IsInvalid()) continue;
        const bool act = bi.IsActive(r.id);
        if (!act && !r.wasActive) continue;
        r.wasActive = act;
        Moved m;
        m.key = key;
        RVec3 p;
        JPH::Quat q;
        bi.GetPositionAndRotation(r.id, p, q);
        m.pose.pos = P(Vec3(p)), m.pose.rot = P(q);
        if (act) m.vel = P(bi.GetLinearVelocity(r.id)), m.spin = P(bi.GetAngularVelocity(r.id));
        m.resting = !act;
        r.b.pose = m.pose;
        d_->moved[key] = m;
    }
}

void PhysicsEngine::takeMoved(std::vector<Moved>& out) {
    out.clear();
    for (auto& [k, m] : d_->moved) out.push_back(m);
    d_->moved.clear();
}

size_t PhysicsEngine::bodies() const { return d_->system.GetNumBodies(); }

const char* PhysicsEngine::credit() {
    return "Physics: Jolt Physics, Copyright (c) 2021 Jorrit Rouwe and contributors, MIT licence (github.com/jrouwe/JoltPhysics)";
}

} // namespace animus
