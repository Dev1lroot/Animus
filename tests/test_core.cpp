// SPDX-License-Identifier: AGPL-3.0-or-later
// Headless tests for the geometry kernel.
#include "core/BodyFile.h"
#include "core/Animation.h"
#include "core/Blueprint.h"
#include "core/HiddenLines.h"
#include "core/Physics.h"
#include "core/Components.h"
#include "core/Document.h"
#include "core/Skeleton.h"
#include "core/Effects.h"
#include "core/Walker.h"
#include "core/Bake.h"
#include "core/Mesh.h"
#include "core/MechParts.h"
#include "core/Primitives.h"
#include "core/RoundCorners.h"
#include "core/Rotors.h"
#include "core/GearNotch.h"
#include "core/GearAdapt.h"
#include "core/ScrewThread.h"
#include "core/Slicer.h"
#include "core/Solids.h"
#include "core/Terrain.h"
#include "core/TextureMapping.h"
#include "core/Material.h"
#include "core/MaterialGraph.h"
#include "core/FollowMe.h"
#include "core/ImageTrace.h"
#include "core/Triangulate.h"
#include "core/Units.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace forma;

static int g_failed = 0, g_passed = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (cond) ++g_passed;                                                          \
        else { ++g_failed; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

#define CHECK_EQ(a, b)                                                                              \
    do {                                                                                            \
        auto va_ = (a); auto vb_ = (b);                                                             \
        if (va_ == vb_) ++g_passed;                                                                 \
        else { ++g_failed; std::printf("  FAIL %s:%d: %s == %s (%g vs %g)\n", __FILE__, __LINE__,  \
                                       #a, #b, double(va_), double(vb_)); }                         \
    } while (0)

static void rect(Mesh& m, double x0, double y0, double x1, double y1, double z = 0) {
    m.drawPolyline({{x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z}}, true);
}

static Id onlyFace(const Mesh& m) {
    for (Id f = 0; f < (Id)m.faces.size(); ++f)
        if (m.faces[f].alive) return f;
    return kNone;
}

static double totalArea(const Mesh& m) {
    double a = 0;
    for (Id f = 0; f < (Id)m.faces.size(); ++f)
        if (m.faces[f].alive) a += m.faceArea(f);
    return a;
}

static void test(const char* name, const std::function<void()>& fn) {
    int before = g_failed;
    fn();
    std::printf("%s %s\n", g_failed == before ? "[ ok ]" : "[FAIL]", name);
}

int main() {
    test("round parts piece by piece: helical teeth, threads, teeth between threads", [] {
        const double mm = 0.001;
        auto closed = [](const Mesh& m) {
            std::string why;
            const bool ok = isSolid(m, &why);
            if (!ok) std::printf("    not solid: %s\n", why.c_str());
            return ok;
        };
        // A helical gear: closed, and its teeth turned at the top by length × tan(helix) / pitch radius.
        GearParams g;
        g.module = 1 * mm;
        g.teeth = 20;
        g.helixAngle = 20;
        g.faceWidth = 10 * mm;
        g.bore = 5 * mm;
        Mesh hel;
        std::string err;
        CHECK(buildGear(g, hel, nullptr, nullptr, &err));
        CHECK(closed(hel));
        // A tip's middle at the bottom and at the top.
        auto tipAngle = [&](double z, double around) {   // (the middle of the tip about there: its points at the tip radius)
            double sum = 0;
            int n = 0;
            for (const Vertex& v : hel.vertices) {
                const double a = std::atan2(v.p.y, v.p.x);
                if (std::fabs(v.p.z - z) < 1e-9 && std::hypot(v.p.x, v.p.y) > 10.999 * mm && std::fabs(a - around) < 0.12) {
                    sum += a;
                    ++n;
                }
            }
            return n ? sum / n : 99.0;
        };
        const double twist = 10 * mm * std::tan(20 * kPi / 180) / (10 * mm);
        CHECK(std::fabs(tipAngle(0, 0)) < 1e-6 && std::fabs(tipAngle(10 * mm, twist) - twist) < 1e-6);
        // A worm: a 20° thread of pitch π m, plain shaft at both ends; and a lead screw (Tr 8 × 1.5) with gear teeth
        // in the middle.
        ShaftPiece plainLo, worm, plainHi;
        plainLo.kind = plainHi.kind = ShaftPiece::Plain;
        plainLo.radius = plainHi.radius = 4 * mm;
        plainLo.z0 = 0;
        plainLo.z1 = 5 * mm;
        worm.kind = ShaftPiece::Thread;
        worm.z0 = 5 * mm;
        worm.z1 = 25 * mm;
        worm.radius = 5 * mm;
        worm.thread.pitch = kPi * mm;
        worm.thread.depth = 2.25 * mm;
        worm.thread.flankAngle = 20;
        worm.thread.pitchLine = 1.25 / 2.25;
        plainHi.z0 = 25 * mm;
        plainHi.z1 = 30 * mm;
        Mesh w;
        CHECK(buildShaft({plainLo, worm, plainHi}, 1 * mm, 24, w, &err));
        CHECK(closed(w));
        for (int starts : {1, 2}) {
            ShaftPiece t1, gear, t2;
            t1.kind = t2.kind = ShaftPiece::Thread;
            t1.radius = t2.radius = 4 * mm;
            t1.thread.pitch = t2.thread.pitch = 1.5 * mm;
            t1.thread.depth = t2.thread.depth = 0.75 * mm;
            t1.thread.starts = t2.thread.starts = starts;
            t1.z0 = 0;
            t1.z1 = 20 * mm;
            gear.kind = ShaftPiece::Gear;
            gear.z0 = 20 * mm;
            gear.z1 = 26 * mm;
            gear.gear.module = 0.5 * mm;
            gear.gear.teeth = 16;
            gear.gear.helixAngle = starts == 2 ? -15 : 0;
            t2.z0 = 26 * mm;
            t2.z1 = 50 * mm;
            Mesh ls;
            CHECK(buildShaft({t1, gear, t2}, 0, 0, ls, &err));
            CHECK(closed(ls));
        }
    });

    test("make gears: a worm and its wheel, slanted gears, a lead screw", [] {
        auto cylinder = [](double r, double h, int sides) {
            PrimitiveParams p;
            p.kind = PrimitiveKind::Cylinder;
            p.radius = r;
            p.height = h;
            p.segments = sides;
            Mesh m;
            CHECK(buildPrimitive(p, m));
            return m;
        };
        const double mm = 0.001;
        ModelState st;
        auto addDef = [&](const char* name, Mesh m) {
            ComponentDef d;
            d.name = name;
            d.mesh = std::move(m);
            st.defs.push_back(std::move(d));
            return (Id)st.defs.size() - 1;
        };
        auto place = [&](Id def, const Mat4& xf) {
            Instance in;
            in.def = def;
            in.xf = xf;
            st.instances.push_back(in);
            return (Id)st.instances.size() - 1;
        };
        // A wheel (R 15, 6 thick, axis Z) and a rod (R 5, 40 long) across it along X, 0.3 mm too far.
        const Id iWheel = place(addDef("Wheel", cylinder(15 * mm, 6 * mm, 48)), Mat4::translation({0, 0, -3 * mm}) * Mat4::rotation({0, 0, 1}, 0.2));
        const Id iWorm = place(addDef("Worm", cylinder(5 * mm, 40 * mm, 32)),
                               Mat4::translation({-20 * mm, 20.3 * mm, 0.4 * mm}) * Mat4::rotation({0, 1, 0}, kPi / 2) * Mat4::rotation({0, 0, 1}, 0.9));
        // Two gears side by side (R 12, R 9), and a rod (R 4, 60 long) along the first: a lead screw.
        const Id iA = place(addDef("A", cylinder(12 * mm, 8 * mm, 40)), Mat4::translation({0, -60 * mm, 0}));
        const Id iB = place(addDef("B", cylinder(9 * mm, 8 * mm, 32)), Mat4::translation({21 * mm, -60 * mm, 0}) * Mat4::rotation({0, 0, 1}, 0.5));
        const Id iL = place(addDef("Lead", cylinder(4 * mm, 60 * mm, 32)), Mat4::translation({-16 * mm, -60 * mm, -20 * mm}));
        GearUpOptions o;
        o.module = 1 * mm;
        o.helixAngle = 20;
        o.backlash = 0.06 * mm;
        o.roles[iL] = GearRole::LeadScrew;
        GearUpPlan plan;
        std::string err;
        CHECK(planGears(st, {iWheel, iWorm, iA, iB, iL}, o, plan, &err));
        if (!err.empty()) std::printf("    %s\n", err.c_str());
        auto part = [&](Id inst) -> const GearUpPart& {
            for (const GearUpPart& P : plan.parts)
                if (P.instance == inst) return P;
            return plan.parts.front();
        };
        const GearUpPart &W = part(iWorm), &H = part(iWheel), &A = part(iA), &B = part(iB), &L = part(iL);
        CHECK(W.role == GearRole::Worm && H.role == GearRole::WormWheel && A.role == GearRole::Gear && L.role == GearRole::LeadScrew);
        CHECK(H.teeth == 30 && W.starts == 1 && std::fabs(W.pitch - kPi * mm) < 1e-12);
        CHECK(std::fabs(W.leadAngle - std::atan(0.1) * 180 / kPi) < 1e-9);
        CHECK(std::fabs(W.move.length() - 0.3 * mm) < 1e-9 || std::fabs(H.move.length() - 0.3 * mm) < 1e-9);
        CHECK(std::fabs(std::fabs(H.speed / W.speed) - 1.0 / 30) < 1e-9);
        CHECK(std::fabs(L.pitch - 1.5 * mm) < 1e-12 && L.teeth == 8);
        CHECK(std::fabs(std::fabs(L.speed / A.speed) - 24.0 / 8) < 1e-9);
        // Slanted the other way from each other; the wheel as the worm.
        CHECK(A.bands.size() == 1 && B.bands.size() == 1 && A.bands[0].helix == -B.bands[0].helix && std::fabs(A.bands[0].helix) == 20);
        CHECK(H.bands.size() == 1 && std::fabs(H.bands[0].helix - W.leadAngle) < 1e-9);
        CHECK(W.bands.size() == 1 && W.bands[0].worm);
        // The lead screw: threads either side of its teeth, even with teeth all along the others.
        CHECK(L.pieces.size() == 3 && L.pieces[0].kind == ShaftPiece::Thread && L.pieces[1].kind == ShaftPiece::Gear &&
              L.pieces[2].kind == ShaftPiece::Thread);
        {
            GearUpOptions w = o;
            w.wholeLength = true;
            GearUpPlan pw;
            CHECK(planGears(st, {iWheel, iWorm, iA, iB, iL}, w, pw, &err));
            for (const GearUpPart& P : pw.parts)
                if (P.instance == iL)
                    CHECK(P.pieces.size() == 3 && P.pieces[0].kind == ShaftPiece::Thread && P.pieces[2].kind == ShaftPiece::Thread);
                else if (P.instance == iB)
                    CHECK(P.pieces.size() == 1 && P.pieces[0].kind == ShaftPiece::Gear);
            // Left on Automatic, the long rod is a gear, and the notes say how to make it an actuator.
            GearUpOptions a = o;
            a.roles.clear();
            GearUpPlan pa;
            CHECK(planGears(st, {iA, iL}, a, pa, &err));
            bool hinted = false;
            for (const std::string& s : pa.notes) hinted |= s.find("Lead is a long rod: to make it an actuator") != std::string::npos;
            CHECK(hinted);
        }
        bool notedWorm = false, notedLead = false;
        for (const std::string& s : plan.notes) {
            notedWorm |= s.find("once every 30 turns") != std::string::npos;
            notedLead |= s.find("travels 1.5 mm per turn") != std::string::npos;
        }
        CHECK(notedWorm && notedLead);

        ModelState after = st;
        CHECK(applyGears(after, plan, &err));
        for (const GearUpPart& P : plan.parts) {
            std::string why;
            const bool ok = isSolid(after.defs[P.def].mesh, &why);
            if (!ok) std::printf("    %s not solid: %s\n", P.name.c_str(), why.c_str());
            CHECK(ok);
        }
        // Turning at their speeds, slice by slice along them, the teeth of gears side by side never go into each
        // other (their outlines, slanted as built, at 9 heights).
        auto turned = [&](const GearUpPart& X, double t) {
            const Vec3 c = X.base + X.move;
            return Mat4::translation(c) * Mat4::rotation(X.axis, t * X.speed) * Mat4::translation(c * -1.0) * after.instances[X.instance].xf;
        };
        auto slice = [&](const GearUpPart& X, double z, double t, std::vector<Vec2>& w) {
            w.clear();
            const double zd = z - (X.base + X.move).z; // (axes along +Z, not scaled)
            for (const ShaftPiece& c : X.pieces) {
                if (c.kind != ShaftPiece::Gear || zd < c.z0 || zd > c.z1) continue;
                const double r = c.gear.module * c.gear.teeth / 2, a = std::tan(c.gear.helixAngle * kPi / 180) / r * zd;
                const Mat4 xf = turned(X, t);
                for (const Vec2& q0 : spurGearOutline(c.gear)) {
                    const Vec2 q(q0.x * std::cos(a) - q0.y * std::sin(a), q0.x * std::sin(a) + q0.y * std::cos(a));
                    const Vec3 L = X.shape.base + X.shape.ref * q.x + X.shape.axis.cross(X.shape.ref) * q.y + X.shape.axis * zd;
                    const Vec3 W = xf.transformPoint(L);
                    w.push_back({W.x, W.y});
                }
            }
            return !w.empty();
        };
        auto inside2 = [](const std::vector<Vec2>& poly, Vec2 q) {
            bool c = false;
            for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
                if (((poly[i].y > q.y) != (poly[j].y > q.y)) &&
                    (q.x < (poly[j].x - poly[i].x) * (q.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x))
                    c = !c;
            return c;
        };
        double deepest2 = 0;
        for (const auto& [p, q] : {std::make_pair(&A, &B), std::make_pair(&A, &L)})
            for (int step = 0; step < 16; ++step)
                for (int h = 0; h <= 8; ++h) {
                    const double t = 2 * kPi * step / 16 / 8, z = (0.2 + 7.6 * h / 8) * mm;
                    std::vector<Vec2> P2, Q2;
                    if (!slice(*p, z, t, P2) || !slice(*q, z, t, Q2)) continue;
                    for (const auto* pq : {&P2, &Q2})
                        for (const Vec2& v : *pq) {
                            const auto& other = pq == &P2 ? Q2 : P2;
                            if (!inside2(other, v)) continue;
                            double d = 1e9;
                            for (size_t i = 0; i < other.size(); ++i) {
                                const Vec2 s0 = other[i], dd = other[(i + 1) % other.size()] - s0;
                                const double u = std::clamp((v - s0).dot(dd) / dd.dot(dd), 0.0, 1.0);
                                d = std::min(d, (s0 + dd * u - v).length());
                            }
                            deepest2 = std::max(deepest2, d);
                        }
                }
        if (deepest2 > 1e-6) std::printf("    slanted teeth into each other: %g mm\n", deepest2 / mm);
        CHECK(deepest2 < 1e-6);
        // The worm and its wheel: turning together, the wheel's teeth (all their points) never go into the worm's
        // thread (as it is meant to be: its profile along its helix) by more than 2 % of a tooth.
        const ShaftPiece* thr = nullptr;
        for (const ShaftPiece& c : W.pieces)
            if (c.kind == ShaftPiece::Thread) thr = &c;
        CHECK(thr != nullptr);
        double wormDeepest = 0;
        if (thr) {
            const ThreadForm& T = thr->thread;
            const double f = T.depth * std::tan(T.flankAngle * kPi / 180) / T.pitch, cr = 0.5 - 2 * f * (1 - T.pitchLine),
                         g = 1 - cr - 2 * f;
            auto height = [&](double u) { // 0 root .. 1 crest, u in pitches
                u -= std::floor(u);
                if (u < g) return 0.0;
                if (u < g + f) return (u - g) / f;
                if (u < g + f + cr) return 1.0;
                return 1 - (u - g - f - cr) / f;
            };
            const int hd = T.leftHand ? -1 : 1;
            for (int step = 0; step < 24; ++step) {
                const double t = 2 * kPi * step / 24 / std::fabs(W.speed); // a turn of the worm
                const Mat4 xh = turned(H, t), xwInv = turned(W, t).inverted();
                for (const Vertex& v : after.defs[H.def].mesh.vertices) {
                    const Vec3 w = xh.transformPoint(v.p), c = H.base + H.move;
                    if (((w - c) - H.axis * (w - c).dot(H.axis)).length() < H.pitchRadius - 1.25 * mm) continue;
                    const Vec3 q = xwInv.transformPoint(w) - W.shape.base;
                    const double zd = q.dot(W.shape.axis), x = q.dot(W.shape.ref), y = q.dot(W.shape.axis.cross(W.shape.ref));
                    if (zd < thr->z0 || zd > thr->z1) continue;
                    const double th = std::atan2(y, x), r = std::hypot(x, y);
                    const double u = (zd - T.phase * T.pitch - hd * T.starts * T.pitch * th / (2 * kPi)) / T.pitch;
                    const double surface = thr->radius - T.depth * (1 - height(u));
                    wormDeepest = std::max(wormDeepest, surface - r);
                }
            }
        }
        std::printf("    wheel teeth into the worm: at most %.4f mm\n", wormDeepest / mm);
        CHECK(wormDeepest < 0.02 * mm);
        CHECK(after.instances[iWorm].xf.transformPoint(Vec3()).y > 0); // (it stayed on its side)
    });

    test("gears from touching round parts", [] {
        // A disc, a rod upside down and a tube placed by eye around it (a little off), one of them scaled; a box and
        // a far rod also selected. They become gears of one tooth size that mesh, and keep meshing as they turn.
        auto cylinder = [](double r, double h, int sides) {
            PrimitiveParams p;
            p.kind = PrimitiveKind::Cylinder;
            p.radius = r;
            p.height = h;
            p.segments = sides;
            Mesh m;
            CHECK(buildPrimitive(p, m));
            return m;
        };
        auto tube = [](double r, double hole, double h, int sides) {
            Mesh m;
            std::vector<Id> o0, o1, i0, i1;
            for (int k = 0; k < sides; ++k) {
                const double a = 2 * kPi * k / sides;
                o0.push_back(m.addVertex({r * std::cos(a), r * std::sin(a), 0}));
                o1.push_back(m.addVertex({r * std::cos(a), r * std::sin(a), h}));
                i0.push_back(m.addVertex({hole * std::cos(a), hole * std::sin(a), 0}));
                i1.push_back(m.addVertex({hole * std::cos(a), hole * std::sin(a), h}));
            }
            m.addFaceRaw(o0, {i0}, {0, 0, -1});
            m.addFaceRaw(o1, {i1}, {0, 0, 1});
            for (int k = 0; k < sides; ++k) {
                const int j = (k + 1) % sides;
                const double a = 2 * kPi * (k + 0.5) / sides;
                m.addFaceRaw({o0[k], o0[j], o1[j], o1[k]}, {}, {std::cos(a), std::sin(a), 0});
                m.addFaceRaw({i0[k], i0[j], i1[j], i1[k]}, {}, {-std::cos(a), -std::sin(a), 0});
            }
            return m;
        };
        const double mm = 0.001;
        ModelState st;
        auto addDef = [&](const char* name, Mesh m) {
            ComponentDef d;
            d.name = name;
            d.mesh = std::move(m);
            st.defs.push_back(std::move(d));
            return (Id)st.defs.size() - 1;
        };
        auto place = [&](Id def, const Mat4& xf) {
            Instance in;
            in.def = def;
            in.xf = xf;
            st.instances.push_back(in);
            return (Id)st.instances.size() - 1;
        };
        const Id disc = addDef("Disc", cylinder(10 * mm, 8 * mm, 32));
        const Id rod = addDef("Rod", cylinder(6 * mm, 40 * mm, 24));
        const Id ring = addDef("Ring", tube(7.5 * mm, 1.5 * mm, 3 * mm, 40)); // placed twice as big: R 15, hole 3
        PrimitiveParams bp;
        bp.kind = PrimitiveKind::Box;
        bp.width = bp.depth = bp.height = 10 * mm;
        Mesh boxMesh;
        CHECK(buildPrimitive(bp, boxMesh));
        const Id box = addDef("Box", std::move(boxMesh));
        const double rodAt = 40 * kPi / 180, ringAt = 200 * kPi / 180;
        const Id iDisc = place(disc, Mat4::rotation({0, 0, 1}, 0.3));
        // The rod upside down (its axis -Z), from z = 30 down to -10, 0.3 mm too far out.
        const Id iRod = place(rod, Mat4::translation(Vec3(std::cos(rodAt), std::sin(rodAt), 0) * (16.3 * mm) + Vec3(0, 0, 30 * mm)) *
                                       Mat4::rotation({1, 0, 0}, kPi) * Mat4::rotation({0, 0, 1}, 1.1));
        const Id iRing = place(ring, Mat4::translation(Vec3(std::cos(ringAt), std::sin(ringAt), 0) * (24.8 * mm) + Vec3(0, 0, 2 * mm)) *
                                         Mat4::rotation({0, 0, 1}, 0.7) * Mat4::scale({2, 2, 2}));
        const Id iBox = place(box, Mat4::translation({0, 50 * mm, 0}));
        const Id iFar = place(rod, Mat4::translation({0, -80 * mm, 0}));
        RoundShape rs;
        CHECK(findRoundShape(st.defs[ring].mesh, rs));
        CHECK(std::fabs(rs.radius - 7.5 * mm) < 1e-9 && std::fabs(rs.bore - 1.5 * mm) < 1e-9 && std::fabs(rs.length - 3 * mm) < 1e-9);
        CHECK(!findRoundShape(st.defs[box].mesh, rs));

        GearUpOptions o;
        o.module = 1 * mm;
        GearUpPlan plan;
        std::string err;
        CHECK(planGears(st, {iDisc, iRod, iRing, iBox, iFar}, o, plan, &err));
        auto part = [&](Id inst) -> const GearUpPart& {
            for (const GearUpPart& P : plan.parts)
                if (P.instance == inst) return P;
            return plan.parts.front();
        };
        CHECK(part(iDisc).teeth == 20 && part(iRod).teeth == 12 && part(iRing).teeth == 30);
        CHECK(part(iDisc).anchor == false && part(iRing).anchor); // the most teeth stays put
        CHECK(part(iBox).group < 0 && part(iFar).group < 0);
        CHECK(plan.notes.size() >= 2);
        // ring -> disc -> rod: same way as the ring; the rod is upside down, so the other way about its own axis
        CHECK(std::fabs(part(iRod).speed + (30.0 / 20) * (20.0 / 12)) < 1e-9);
        CHECK(!plan.fitting.empty() || !plan.possible.empty());
        // The rod gets teeth only where the disc is (z 0..8 of 40, and a tooth size more each way).
        CHECK(part(iRod).bands.size() == 1);
        CHECK(applyGears(st, plan, &err));

        // Every definition is closed: each edge between exactly two faces.
        for (Id d : {disc, rod, ring}) {
            const Mesh& m = st.defs[d].mesh;
            std::map<std::pair<Id, Id>, int> use;
            for (const Face& F : m.faces) {
                if (!F.alive) continue;
                std::vector<std::vector<Id>> loops = F.holes;
                loops.push_back(F.outer);
                for (const auto& L : loops)
                    for (size_t i = 0; i < L.size(); ++i) use[{std::min(L[i], L[(i + 1) % L.size()]), std::max(L[i], L[(i + 1) % L.size()])}]++;
            }
            int bad = 0;
            for (const auto& [e, n] : use) bad += n != 2;
            CHECK(bad == 0);
        }
        // The rod: plain (radius 6) at its ends, teeth (tips at 7) in the band.
        {
            const Mesh& m = st.defs[rod].mesh;
            // (Upside down from z 30 to -10: the disc's z 0..8 is the rod's own 22..30.)
            double rEnd = 0, rTip = 0;
            for (const Vertex& v : m.vertices) {
                const double r = std::hypot(v.p.x, v.p.y);
                if (v.p.z < 15 * mm) rEnd = std::max(rEnd, r);
                rTip = std::max(rTip, r);
            }
            CHECK(std::fabs(rTip - 7 * mm) < 1e-6);
            CHECK(std::fabs(rEnd - 6 * mm) < 1e-6);
            const GearUpPart& R = part(iRod);
            const double z0 = R.shape.base.z + R.shape.axis.z * R.bands[0].z0, z1 = R.shape.base.z + R.shape.axis.z * R.bands[0].z1;
            CHECK(std::fabs(std::min(z0, z1) - 21 * mm) < 1e-9 && std::fabs(std::max(z0, z1) - 31 * mm) < 1e-9);
        }
        // Centre distances exact, and the teeth never run into each other while turning at their speeds.
        const Vec3 A(0, 0, 1);
        auto outline = [&](const GearUpPart& P, double turn) {
            const Mat4& xf = st.instances[P.instance].xf;
            const Vec3 c = xf.transformPoint(P.shape.base);
            const Mat4 R = Mat4::translation(c) * Mat4::rotation(P.axis, turn * P.speed) *
                           Mat4::translation(c * -1.0);
            std::vector<Vec2> w;
            for (const Vec2& q : spurGearOutline(P.gear)) {
                const Vec3 L = P.shape.base + P.shape.ref * q.x + P.shape.axis.cross(P.shape.ref) * q.y;
                const Vec3 W = R.transformPoint(xf.transformPoint(L));
                w.push_back({W.x, W.y});
            }
            return w;
        };
        auto inside = [](const std::vector<Vec2>& poly, Vec2 q) {
            bool c = false;
            for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
                if (((poly[i].y > q.y) != (poly[j].y > q.y)) &&
                    (q.x < (poly[j].x - poly[i].x) * (q.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x))
                    c = !c;
            return c;
        };
        for (const GearUpPair& pr : plan.pairs) {
            const Vec3 a = st.instances[plan.parts[pr.a].instance].xf.transformPoint(plan.parts[pr.a].shape.base);
            const Vec3 b = st.instances[plan.parts[pr.b].instance].xf.transformPoint(plan.parts[pr.b].shape.base);
            CHECK(std::fabs(std::hypot(a.x - b.x, a.y - b.y) - pr.target) < 1e-9);
        }
        double deepest = 0;
        for (int step = 0; step <= 30; ++step) {
            const double turn = step * 2 * kPi / 30 / 10;
            for (const GearUpPair& pr : plan.pairs) {
                const auto P = outline(plan.parts[pr.a], turn), Q = outline(plan.parts[pr.b], turn);
                for (const auto* pq : {&P, &Q})
                    for (const Vec2& q : *pq) {
                        const auto& other = pq == &P ? Q : P;
                        if (!inside(other, q)) continue;
                        double d = 1e9;
                        for (size_t i = 0; i < other.size(); ++i) {
                            const Vec2 s0 = other[i], dd = other[(i + 1) % other.size()] - s0;
                            const double t = std::clamp((q - s0).dot(dd) / dd.dot(dd), 0.0, 1.0);
                            d = std::min(d, (s0 + dd * t - q).length());
                        }
                        deepest = std::max(deepest, d);
                    }
            }
        }
        // (12 teeth are undercut a little: a hundredth of the tooth size.)
        CHECK(deepest < 0.02 * mm);
        // Nothing that fits and nothing selected: plain words.
        GearUpPlan none;
        CHECK(!planGears(st, {iBox, iFar}, o, none, &err) && !err.empty());
    });

    test("primitives sized by an edge", [] {
        // Every edge of a Platonic solid, and the base edges of a cylinder or cone, come out as long as asked.
        for (PrimitiveKind k : {PrimitiveKind::Tetrahedron, PrimitiveKind::Octahedron, PrimitiveKind::Dodecahedron,
                                PrimitiveKind::Icosahedron, PrimitiveKind::Cylinder, PrimitiveKind::Cone}) {
            for (int sides : {5, 6, 7}) {
                PrimitiveParams p;
                p.kind = k;
                p.segments = sides;
                p.smooth = false;
                p.radius = primitiveRadiusForEdge(p, 0.3);
                Mesh m;
                CHECK(buildPrimitive(p, m));
                int n = 0;
                for (const Edge& e : m.edges) {
                    if (!e.alive) continue;
                    const Vec3 a = m.pos(e.v[0]), b = m.pos(e.v[1]);
                    const bool base = std::fabs(a.z) < 1e-9 && std::fabs(b.z) < 1e-9;
                    if (k >= PrimitiveKind::Tetrahedron || base) {
                        CHECK(std::fabs((b - a).length() - 0.3) < 1e-9);
                        ++n;
                    }
                }
                CHECK(n >= std::min(sides, 6));
            }
        }
        // A hexagon's edge is its radius; a pentagon's is not.
        CHECK(std::fabs(polygonEdge(6, 1.0) - 1.0) < 1e-12);
        CHECK(std::fabs(polygonRadius(5, 1.0) - 0.8506508083520399) < 1e-12);
        CHECK(std::fabs(polygonEdge(5, polygonRadius(5, 0.25)) - 0.25) < 1e-12);
    });
    test("triangulate square with hole", [] {
        std::vector<std::vector<Vec2>> loops = {
            {{0, 0}, {4, 0}, {4, 4}, {0, 4}},
            {{1, 1}, {1, 3}, {3, 3}, {3, 1}},
        };
        auto tris = triangulatePolygon(loops);
        CHECK_EQ((int)tris.size(), 8);
        std::vector<Vec2> all;
        for (auto& l : loops) all.insert(all.end(), l.begin(), l.end());
        double area = 0;
        for (auto& t : tris) area += (all[t[1]] - all[t[0]]).cross(all[t[2]] - all[t[0]]) * 0.5;
        CHECK(std::fabs(area - 12.0) < 1e-9);
    });

    test("triangulate concave L", [] {
        std::vector<std::vector<Vec2>> loops = {{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}};
        auto tris = triangulatePolygon(loops);
        CHECK_EQ((int)tris.size(), 4);
        double area = 0;
        for (auto& t : tris) area += (loops[0][t[1]] - loops[0][t[0]]).cross(loops[0][t[2]] - loops[0][t[0]]) * 0.5;
        CHECK(std::fabs(area - 3.0) < 1e-9);
    });

    test("four lines make a face", [] {
        Mesh m;
        m.drawLine({0, 0, 0}, {1, 0, 0});
        m.drawLine({1, 0, 0}, {1, 1, 0});
        m.drawLine({1, 1, 0}, {0, 1, 0});
        CHECK_EQ(m.aliveFaceCount(), 0);
        m.drawLine({0, 1, 0}, {0, 0, 0});
        CHECK_EQ(m.aliveFaceCount(), 1);
        CHECK_EQ(m.aliveEdgeCount(), 4);
        Id f = onlyFace(m);
        CHECK(std::fabs(m.faceArea(f) - 1.0) < 1e-9);
        // Ground faces face down like SketchUp.
        CHECK(m.faces[f].normal.z < -0.99);
        CHECK_EQ((int)m.faces[f].outer.size(), 4);
    });

    test("non-triangulated n-gon", [] {
        Mesh m;
        std::vector<Vec3> pts;
        for (int i = 0; i < 7; ++i) pts.push_back({std::cos(i * 2 * kPi / 7), std::sin(i * 2 * kPi / 7), 0.5});
        m.drawPolyline(pts, true);
        CHECK_EQ(m.aliveFaceCount(), 1);
        CHECK_EQ((int)m.faces[onlyFace(m)].outer.size(), 7);
    });

    test("crossing lines split each other", [] {
        Mesh m;
        m.drawLine({-1, 0, 0}, {1, 0, 0});
        m.drawLine({0, -1, 0}, {0, 1, 0});
        CHECK_EQ(m.aliveEdgeCount(), 4);
        CHECK_EQ(m.aliveVertexCount(), 5);
        CHECK(m.findVertex({0, 0, 0}) != kNone);
    });

    test("line across face splits it", [] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        CHECK_EQ(m.aliveFaceCount(), 1);
        m.drawLine({1, 0, 0}, {1, 1, 0});
        CHECK_EQ(m.aliveFaceCount(), 2);
        CHECK(std::fabs(totalArea(m) - 2.0) < 1e-9);
        // Diagonal line through an existing vertex-free interior
        m.drawLine({0, 0, 0}, {1, 1, 0});
        CHECK_EQ(m.aliveFaceCount(), 3);
        CHECK(std::fabs(totalArea(m) - 2.0) < 1e-9);
    });

    test("split face keeps material", [] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        m.faces[onlyFace(m)].front.material = 3;
        m.drawLine({1, -0.5, 0}, {1, 1.5, 0}); // crosses the boundary on both sides
        int painted = 0;
        for (const Face& f : m.faces)
            if (f.alive && f.front.material == 3) ++painted;
        CHECK_EQ(painted, 2);
        CHECK_EQ(m.aliveFaceCount(), 2);
    });

    test("rectangle inside face makes a hole", [] {
        Mesh m;
        rect(m, 0, 0, 4, 4);
        rect(m, 1, 1, 3, 3);
        CHECK_EQ(m.aliveFaceCount(), 2);
        int withHole = 0;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].holes.size() == 1) {
                ++withHole;
                CHECK(std::fabs(m.faceArea(f) - 12.0) < 1e-9);
            }
        CHECK_EQ(withHole, 1);
        CHECK(std::fabs(totalArea(m) - 16.0) < 1e-9);
    });

    test("rectangle around face makes a hole", [] {
        Mesh m;
        rect(m, 1, 1, 3, 3);
        rect(m, 0, 0, 4, 4);
        CHECK_EQ(m.aliveFaceCount(), 2);
        CHECK(std::fabs(totalArea(m) - 16.0) < 1e-9);
    });

    test("overlapping rectangles", [] {
        Mesh m;
        rect(m, 0, 0, 2, 2);
        rect(m, 1, 1, 3, 3);
        CHECK_EQ(m.aliveFaceCount(), 3);
        CHECK(std::fabs(totalArea(m) - 7.0) < 1e-9);
    });

    test("erase dividing edge merges faces", [] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        auto e = m.drawLine({1, 0, 0}, {1, 1, 0});
        CHECK_EQ(m.aliveFaceCount(), 2);
        m.eraseEdge(e[0], true);
        CHECK_EQ(m.aliveFaceCount(), 1);
        CHECK_EQ(m.aliveEdgeCount(), 4); // collinear pieces re-merged
        CHECK(std::fabs(totalArea(m) - 2.0) < 1e-9);
    });

    test("erase boundary edge removes face", [] {
        Mesh m;
        rect(m, 0, 0, 1, 1);
        Id e = m.findEdge(m.findVertex({0, 0, 0}), m.findVertex({1, 0, 0}));
        m.eraseEdge(e, true);
        CHECK_EQ(m.aliveFaceCount(), 0);
        CHECK_EQ(m.aliveEdgeCount(), 3);
    });

    test("retracing an edge heals a face", [] {
        Mesh m;
        rect(m, 0, 0, 1, 1);
        m.eraseFace(onlyFace(m));
        CHECK_EQ(m.aliveFaceCount(), 0);
        m.drawLine({0, 0, 0}, {1, 0, 0});
        CHECK_EQ(m.aliveFaceCount(), 1);
    });

    test("push/pull rectangle to box", [] {
        Mesh m;
        rect(m, 0, 0, 1, 2);
        Id f = onlyFace(m);
        // Face points down (-Z); pulling up is a negative distance along the normal.
        m.pushPull(f, -1.5);
        CHECK_EQ(m.aliveFaceCount(), 6);
        CHECK_EQ(m.aliveEdgeCount(), 12);
        CHECK_EQ(m.aliveVertexCount(), 8);
        CHECK(std::fabs(totalArea(m) - (2 * 2 + 2 * 1.5 * 1 + 2 * 1.5 * 2)) < 1e-9);
        // All normals point outward from the box centre.
        Vec3 c(0.5, 1, 0.75);
        for (Id g = 0; g < (Id)m.faces.size(); ++g) {
            if (!m.faces[g].alive) continue;
            Vec3 p = m.faceInteriorPoint(g);
            CHECK(m.faces[g].normal.dot(p - c) > 0);
        }
    });

    test("push/pull top of box stretches", [] {
        Mesh m;
        rect(m, 0, 0, 1, 1);
        m.pushPull(onlyFace(m), -1);
        Id top = kNone;
        for (Id g = 0; g < (Id)m.faces.size(); ++g)
            if (m.faces[g].alive && m.faces[g].normal.z > 0.99) top = g;
        CHECK(top != kNone);
        m.pushPull(top, 0.5);
        CHECK_EQ(m.aliveFaceCount(), 6);
        CHECK_EQ(m.aliveEdgeCount(), 12);
        CHECK(std::fabs(totalArea(m) - (2 + 4 * 1.5)) < 1e-9);
        m.pushPull(top, -1.0);
        CHECK(std::fabs(totalArea(m) - (2 + 4 * 0.5)) < 1e-9);
    });

    test("push/pull partial face of box top", [] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        m.pushPull(onlyFace(m), -1);
        // Split the top in two and pull up one half.
        m.drawLine({1, 0, 1}, {1, 1, 1});
        Id half = kNone;
        for (Id g = 0; g < (Id)m.faces.size(); ++g)
            if (m.faces[g].alive && m.faces[g].normal.z > 0.99 && m.faceInteriorPoint(g).x > 1) half = g;
        CHECK(half != kNone);
        m.pushPull(half, 1);
        // Expected an L-shaped solid: 8 faces (front/back L faces merged).
        CHECK_EQ(m.aliveFaceCount(), 8);
        double expected = 2 * (2 * 1 + 1 * 1) + 1 * 1 * 2 /*top two*/ + 2 * 1 /*bottom*/ + 1 /*x0 end*/ +
                          2 /*x2 end*/ + 1 /*inner step wall*/;
        CHECK(std::fabs(totalArea(m) - expected) < 1e-9);
    });

    test("push/pull several selected faces at once", [] {
        // Two separate boxes: both tops go up together.
        Mesh m;
        rect(m, 0, 0, 1, 1);
        rect(m, 3, 0, 4, 1);
        std::set<Id> ground;
        for (Id g = 0; g < (Id)m.faces.size(); ++g)
            if (m.faces[g].alive) ground.insert(g);
        CHECK_EQ((int)ground.size(), 2);
        std::vector<Id> moved = m.pushPullFaces(ground, -1);
        CHECK_EQ((int)moved.size(), 2);
        CHECK_EQ(m.aliveFaceCount(), 12);
        CHECK(std::fabs(totalArea(m) - 2 * 6) < 1e-9);

        // Both halves of a split box top pulled up: one region, no inner walls,
        // the dividing line is kept on the new top.
        Mesh b;
        rect(b, 0, 0, 2, 1);
        b.pushPull(onlyFace(b), -1);
        b.drawLine({1, 0, 1}, {1, 1, 1});
        std::set<Id> tops;
        for (Id g = 0; g < (Id)b.faces.size(); ++g)
            if (b.faces[g].alive && b.faces[g].normal.z > 0.99) tops.insert(g);
        CHECK_EQ((int)tops.size(), 2);
        moved = b.pushPullFaces(tops, 1);
        CHECK_EQ((int)moved.size(), 2);
        Vec3 mn, mx;
        bool any;
        b.bounds(mn, mx, any);
        CHECK(std::fabs(mx.z - 2) < 1e-9);
        CHECK_EQ(b.aliveFaceCount(), 7);
        CHECK(std::fabs(totalArea(b) - (2 * 2 + 2 * 2 * 2 + 2 * 1 * 2)) < 1e-9);
        for (Id g : moved) CHECK(b.faces[g].alive && b.faces[g].normal.z > 0.99 && std::fabs(b.faceArea(g) - 1) < 1e-9);

        // Opposite sides of a box: each moves along its own normal.
        Mesh c;
        rect(c, 0, 0, 1, 1);
        c.pushPull(onlyFace(c), -1);
        std::set<Id> sides;
        for (Id g = 0; g < (Id)c.faces.size(); ++g)
            if (c.faces[g].alive && std::fabs(c.faces[g].normal.x) > 0.99) sides.insert(g);
        CHECK_EQ((int)sides.size(), 2);
        c.pushPullFaces(sides, 0.5);
        c.bounds(mn, mx, any);
        CHECK(std::fabs(mn.x + 0.5) < 1e-9 && std::fabs(mx.x - 1.5) < 1e-9);
        CHECK_EQ(c.aliveFaceCount(), 6);
    });

    test("push/pull a flat cut into pieces facing different ways", [] {
        // A rectangle cut by lines and by a rectangle drawn on it; every
        // other piece turned over (drawn from below, imported, reversed).
        // Pulled by the piece facing up: the whole flat becomes one box.
        for (int pick = 0; pick < 2; ++pick)
            for (double d : {1.0, -1.0}) {
                Mesh m;
                m.drawPolyline({{0, 0, 0}, {4, 0, 0}, {4, 3, 0}, {0, 3, 0}}, true);
                m.drawLine({1, 0, 0}, {1, 3, 0});
                m.drawLine({1, 1.5, 0}, {4, 1.5, 0});
                m.drawPolyline({{2, 0.5, 0}, {3, 0.5, 0}, {3, 1, 0}, {2, 1, 0}}, true);
                std::set<Id> all;
                for (Id g = 0; g < (Id)m.faces.size(); ++g)
                    if (m.faces[g].alive) all.insert(g);
                CHECK_EQ((int)all.size(), 4);
                int i = 0;
                for (Id g : all) {
                    if (m.faces[g].normal.z < 0) m.reverseFace(g);
                    if (i++ % 2) m.reverseFace(g);
                }
                Id ref = kNone;
                for (Id g : all)
                    if ((m.faces[g].normal.z > 0) == (pick == 0)) ref = g;
                const double up = d * m.faces[ref].normal.z; // where the region goes
                CHECK_EQ((int)m.pushPullFlips(all, ref).size(), 2);
                m.pushPullFaces(all, d, false, ref);
                Vec3 mn, mx;
                bool any;
                m.bounds(mn, mx, any);
                CHECK(std::fabs(mx.z - std::max(0.0, up)) < 1e-9 && std::fabs(mn.z - std::min(0.0, up)) < 1e-9);
                CHECK(std::fabs(totalArea(m) - (2 * 12 + 14)) < 1e-9);
                int open = 0;
                for (Id e = 0; e < (Id)m.edges.size(); ++e)
                    if (m.edges[e].alive) {
                        int n = 0;
                        for (Id g : m.edgeFaces(e)) n += m.faces[g].alive ? 1 : 0;
                        open += n != 2;
                    }
                CHECK_EQ(open, 0);
                // Outward everywhere: the faces enclose a positive volume.
                double vol = 0;
                for (Id g = 0; g < (Id)m.faces.size(); ++g)
                    if (m.faces[g].alive) vol += m.faceArea(g) * m.faces[g].normal.dot(m.faceInteriorPoint(g)) / 3;
                CHECK(std::fabs(vol - 12) < 1e-9);
            }
    });

    test("push/pull through a solid cuts a hole", [] {
        Mesh m;
        rect(m, 0, 0, 2, 2);
        m.pushPull(onlyFace(m), -1);
        rect(m, 0.5, 0.5, 1.5, 1.5, 1.0);
        Id inner = kNone;
        for (Id g = 0; g < (Id)m.faces.size(); ++g)
            if (m.faces[g].alive && m.faces[g].normal.z > 0.99 && m.faces[g].holes.empty() &&
                std::fabs(m.faceArea(g) - 1.0) < 1e-9)
                inner = g;
        CHECK(inner != kNone);
        m.pushPull(inner, -1.0);
        // top ring, bottom ring, 4 outer sides, 4 inner sides
        CHECK_EQ(m.aliveFaceCount(), 10);
        int rings = 0;
        for (const Face& f : m.faces)
            if (f.alive && f.holes.size() == 1) ++rings;
        CHECK_EQ(rings, 2);
        CHECK(std::fabs(totalArea(m) - (2 * 3 + 4 * 2 + 4 * 1)) < 1e-9);
    });

    // A wall (x 0..4, y 0..0.5, z 0..3) with a door rectangle on the front face
    // that touches the bottom edge.
    auto doorWall = [](Mesh& m) {
        rect(m, 0, 0, 4, 0.5);
        m.pushPull(onlyFace(m), -3);
        m.drawPolyline({{1.5, 0, 0}, {1.5, 0, 2}, {2.5, 0, 2}, {2.5, 0, 0}}, false);
        Id door = kNone;
        for (Id g = 0; g < (Id)m.faces.size(); ++g)
            if (m.faces[g].alive && m.faces[g].normal.y < -0.99 && std::fabs(m.faceArea(g) - 2.0) < 1e-9)
                door = g;
        return door;
    };
    // No two coplanar, opposite-facing faces may overlap (z-fighting).
    auto noCoincidentOpposites = [](const Mesh& m) {
        for (Id a = 0; a < (Id)m.faces.size(); ++a)
            for (Id b = a + 1; b < (Id)m.faces.size(); ++b) {
                if (!m.faces[a].alive || !m.faces[b].alive) continue;
                if (m.faces[a].normal.dot(m.faces[b].normal) > -1 + 1e-6) continue;
                if (!m.facePlane(a).coincident(m.facePlane(b), 1e-6)) continue;
                if (m.pointInFace(b, m.faceInteriorPoint(a), false) ||
                    m.pointInFace(a, m.faceInteriorPoint(b), false))
                    return false;
            }
        return true;
    };

    test("push/pull doorway through a wall cuts the floor", [&] {
        Mesh m;
        Id door = doorWall(m);
        CHECK(door != kNone);
        m.pushPull(door, -0.5);
        CHECK(noCoincidentOpposites(m));
        // front, back, top, 2 ends, 2 bottom pieces, 2 jambs, lintel
        CHECK_EQ(m.aliveFaceCount(), 10);
        double expected = 2 * (12 - 2) + 4 * 0.5 /*top*/ + 2 * 1.5 /*ends*/ + 3 * 0.5 /*bottom*/ +
                          2 * 2 * 0.5 /*jambs*/ + 0.5 /*lintel*/;
        CHECK(std::fabs(totalArea(m) - expected) < 1e-9);
        for (const Edge& e : m.edges)
            if (e.alive) CHECK(!m.edgeFaces(&e - &m.edges[0]).empty());
    });

    test("push/pull doorway recess notches the floor", [&] {
        Mesh m;
        Id door = doorWall(m);
        m.pushPull(door, -0.2);
        CHECK(noCoincidentOpposites(m));
        double expected = 2 * 12 /*front with recess + back*/ + 4 * 0.5 + 2 * 1.5 + (2 - 0.2) /*bottom*/ +
                          2 * 2 * 0.2 + 0.2;
        CHECK(std::fabs(totalArea(m) - expected) < 1e-9);
    });

    // Closed, consistently oriented solid: every edge has exactly two faces that
    // traverse it in opposite directions.
    auto watertight = [](const Mesh& m) {
        for (Id e = 0; e < (Id)m.edges.size(); ++e) {
            if (!m.edges[e].alive) continue;
            std::vector<Id> fs;
            for (Id f : m.edgeFaces(e))
                if (m.faces[f].alive) fs.push_back(f);
            if (fs.empty()) continue; // loose edges (e.g. a Follow Me path)
            if (fs.size() != 2) return false;
            Id a = m.edges[e].v[0], b = m.edges[e].v[1];
            if (m.faceEdgeDirection(fs[0], a, b) + m.faceEdgeDirection(fs[1], a, b) != 0) return false;
        }
        return true;
    };
    auto volume = [](const Mesh& m) {
        double v = 0;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) v += m.pos(m.faces[f].outer[0]).dot(m.faces[f].normal) * m.faceArea(f) / 3;
        return v;
    };
    auto unitCube = [](Mesh& m) {
        rect(m, 0, 0, 1, 1);
        m.pushPull(onlyFace(m), -1);
    };
    auto edgesWhere = [](const Mesh& m, const std::function<bool(const Vec3&, const Vec3&)>& pred) {
        std::set<Id> r;
        for (Id e = 0; e < (Id)m.edges.size(); ++e)
            if (m.edges[e].alive && pred(m.pos(m.edges[e].v[0]), m.pos(m.edges[e].v[1]))) r.insert(e);
        return r;
    };
    // Area cut away from a corner of a square by an N-segment fillet of radius R.
    auto cornerLoss = [](double R, int N) { return R * R - N * 0.5 * R * R * std::sin(kPi / 2 / N); };

    test("gear notches: on a circle, a square, one side, a loose line", [&] {
        auto faceSet = [](const Mesh& m) {
            std::set<Id> s;
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive) s.insert(f);
            return s;
        };
        auto edgeSet = [](const Mesh& m) {
            std::set<Id> s;
            for (Id e = 0; e < (Id)m.edges.size(); ++e)
                if (m.edges[e].alive) s.insert(e);
            return s;
        };
        auto circle = [&](Mesh& m, double r, int n) {
            std::vector<Vec3> pts;
            for (int i = 0; i < n; ++i) pts.push_back(Vec3(r * std::cos(2 * kPi * i / n), r * std::sin(2 * kPi * i / n), 0));
            m.drawPolyline(pts, true, m.newCurveId());
            for (Id f : faceSet(m))
                if (m.faces[f].normal.z < 0) m.reverseFace(f);
        };
        auto closedSolid = [](const Mesh& m) {
            for (Id e = 0; e < (Id)m.edges.size(); ++e) {
                if (!m.edges[e].alive) continue;
                int n = 0;
                for (Id f : m.edgeFaces(e)) n += m.faces[f].alive ? 1 : 0;
                if (n != 2) return false;
            }
            return true;
        };
        GearNotchParams p;
        p.profile = GearNotchParams::Square;
        p.count = 12;
        p.depth = 0.1;
        p.toothWidth = 0.5;

        // A square: 3 teeth a side (corners kept clean), each 1/3 m x 0.1 m.
        {
            Mesh m;
            rect(m, 0, 0, 2, 2);
            Id f = onlyFace(m);
            m.faces[f].front.material = 3;
            const Vec3 n0 = m.faces[f].normal;
            GearNotchResult r;
            std::string err;
            CHECK(gearNotch(m, {f}, {}, p, &r, &err));
            CHECK_EQ(r.teeth, 12);
            CHECK_EQ(r.paths, 1);
            CHECK_EQ(m.aliveFaceCount(), 1);
            CHECK(std::fabs(totalArea(m) - (4 + 12 * (2.0 / 3) * 0.5 * 0.1)) < 1e-9);
            const Id g = onlyFace(m);
            CHECK(m.faces[g].front.material == 3 && m.faces[g].normal.dot(n0) > 0.99); // keeps its look and side
            for (const Vec3& corner : {Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(2, 2, 0), Vec3(0, 2, 0)})
                CHECK(m.findVertex(corner) != kNone);
            // Notches instead: the same amount cut in.
            Mesh c;
            rect(c, 0, 0, 2, 2);
            GearNotchParams q = p;
            q.inward = true;
            CHECK(gearNotch(c, {onlyFace(c)}, {}, q));
            CHECK(std::fabs(totalArea(c) - (4 - 12 * (2.0 / 3) * 0.5 * 0.1)) < 1e-9);
        }
        // A circle (its face, or only its edges): a gear that pulls into a closed solid.
        for (int byEdges = 0; byEdges < 2; ++byEdges)
            for (int prof = 0; prof <= GearNotchParams::Gear; ++prof) {
                Mesh m;
                circle(m, 1, 48);
                GearNotchParams q = p;
                q.profile = (GearNotchParams::Profile)prof;
                q.count = 20;
                GearNotchResult r;
                std::string err;
                const bool ok = byEdges ? gearNotch(m, {}, edgeSet(m), q, &r, &err) : gearNotch(m, faceSet(m), {}, q, &r, &err);
                CHECK(ok);
                if (!ok) std::printf("    %s\n", err.c_str());
                CHECK_EQ(r.teeth, 20);
                CHECK_EQ(m.aliveFaceCount(), 1);
                Vec3 mn, mx;
                bool any;
                m.bounds(mn, mx, any);
                CHECK(mx.x > 1.05 && mx.x < 1.1 + 1e-9); // teeth stand out up to the depth
                const Id f = onlyFace(m);
                m.pushPull(f, -0.3 * m.faces[f].normal.z);
                CHECK(closedSolid(m));
            }
        // One side of a square: teeth only there, outwards.
        {
            Mesh m;
            rect(m, 0, 0, 2, 2);
            const Id e = m.findEdge(m.findVertex({0, 0, 0}), m.findVertex({2, 0, 0}));
            GearNotchParams q = p;
            q.count = 4;
            CHECK(gearNotch(m, {}, {e}, q));
            CHECK_EQ(m.aliveFaceCount(), 1);
            CHECK(std::fabs(totalArea(m) - (4 + 4 * 0.5 * 0.5 * 0.1)) < 1e-9);
            Vec3 mn, mx;
            bool any;
            m.bounds(mn, mx, any);
            CHECK(std::fabs(mn.y + 0.1) < 1e-9 && std::fabs(mx.y - 2) < 1e-9 && std::fabs(mn.x) < 1e-9 && std::fabs(mx.x - 2) < 1e-9);
        }
        // A loose line: a toothed line, ends where they were; flip puts the teeth on the other side.
        for (int flip = 0; flip < 2; ++flip) {
            Mesh m;
            m.drawLine({0, 0, 0}, {3, 0, 0});
            GearNotchParams q = p;
            q.count = 6;
            q.flip = flip;
            GearNotchResult r;
            CHECK(gearNotch(m, {}, edgeSet(m), q, &r));
            CHECK_EQ(r.teeth, 6);
            CHECK_EQ(m.aliveFaceCount(), 0);
            CHECK(m.findVertex({0, 0, 0}) != kNone && m.findVertex({3, 0, 0}) != kNone);
            Vec3 mn, mx;
            bool any;
            m.bounds(mn, mx, any);
            CHECK(flip ? std::fabs(mx.y - 0.1) < 1e-9 : std::fabs(mn.y + 0.1) < 1e-9);
            double len = 0;
            for (Id e : edgeSet(m)) len += m.edgeLength(e);
            CHECK(std::fabs(len - (3 + 6 * 2 * 0.1)) < 1e-9);
        }
        // Spacing instead of a count: one tooth per 0.5 m on a 3 m line.
        {
            Mesh m;
            m.drawLine({0, 0, 0}, {3, 0, 0});
            GearNotchParams q = p;
            q.byCount = false;
            q.pitch = 0.5;
            GearNotchResult r;
            CHECK(gearNotch(m, {}, edgeSet(m), q, &r));
            CHECK_EQ(r.teeth, 6);
        }
        // Refused, nothing changed: the rim of a solid, too deep notches.
        {
            Mesh m;
            circle(m, 1, 32);
            const Id f = onlyFace(m);
            m.pushPull(f, -0.5 * m.faces[f].normal.z);
            const int faces = m.aliveFaceCount();
            std::string err;
            CHECK(!gearNotch(m, {}, edgeSet(m), p, nullptr, &err));
            CHECK(err.find("flat") != std::string::npos);
            CHECK_EQ(m.aliveFaceCount(), faces);
            Mesh c;
            circle(c, 1, 32);
            GearNotchParams q = p;
            q.inward = true;
            q.depth = 2;
            CHECK(!gearNotch(c, faceSet(c), {}, q, nullptr, &err));
            CHECK_EQ(c.aliveFaceCount(), 1);
        }
    });

    test("edge chains: a circle in one click, up to where another edge divides it", [&] {
        auto circlePts = [](int n, double r) {
            std::vector<Vec3> pts;
            for (int i = 0; i < n; ++i) pts.push_back(Vec3(r * std::cos(2 * kPi * i / n), r * std::sin(2 * kPi * i / n), 0));
            return pts;
        };
        Mesh m;
        m.drawPolyline(circlePts(24, 1), true, m.newCurveId());
        CHECK_EQ((int)m.edgeChain(0).size(), 24);
        // Without its curve (an imported circle) it is still smooth: one chain.
        Mesh im;
        im.drawPolyline(circlePts(24, 1), true);
        for (Edge& e : im.edges) e.curve = kNone;
        Id any = kNone;
        for (Id e = 0; e < (Id)im.edges.size() && any == kNone; ++e)
            if (im.edges[e].alive) any = e;
        CHECK_EQ((int)im.edgeChain(any).size(), 24);
        // A line across it divides it into two arcs of 12.
        const Vec3 a(1, 0, 0), b(-1, 0, 0);
        m.drawLine(a, b);
        Id onArc = kNone;
        for (Id e = 0; e < (Id)m.edges.size(); ++e)
            if (m.edges[e].alive && m.edges[e].curve != kNone && (m.pos(m.edges[e].v[0]) + m.pos(m.edges[e].v[1])).y > 0) onArc = e;
        CHECK(onArc != kNone);
        const std::set<Id> arc = m.edgeChain(onArc);
        CHECK_EQ((int)arc.size(), 12);
        for (Id e : arc) CHECK((m.pos(m.edges[e].v[0]) + m.pos(m.edges[e].v[1])).y > 0);
        // A rectangle's sides stay separate (corners).
        Mesh r;
        rect(r, 0, 0, 2, 1);
        for (Id e = 0; e < (Id)r.edges.size(); ++e)
            if (r.edges[e].alive) CHECK_EQ((int)r.edgeChain(e).size(), 1);
    });

    test("a line drawn over edges in its direction replaces them", [&] {
        Mesh m;
        const Id c = m.newCurveId();
        for (Id e : m.drawLine({0, 0, 0}, {1, 0, 0}, c)) m.edges[e].soft = true;
        for (Id e : m.drawLine({1.5, 0, 0}, {3, 0, 0}, c)) m.edges[e].hidden = true;
        const std::vector<Id> line = m.overwriteLine(m.drawLine({-0.5, 0, 0}, {3.5, 0, 0}));
        CHECK_EQ(m.aliveEdgeCount(), 1);
        CHECK_EQ((int)line.size(), 1);
        if (line.size() == 1) {
            const Edge& E = m.edges[line[0]];
            CHECK(!E.soft && !E.hidden && E.curve == kNone);
            CHECK(std::fabs(m.edgeLength(line[0]) - 4) < 1e-9);
        }
        // Where another edge meets the line, the point stays.
        Mesh t;
        t.drawLine({0, 0, 0}, {1, 0, 0});
        t.drawLine({1, 0, 0}, {2, 0, 0});
        t.drawLine({1, 0, 0}, {1, 1, 0});
        t.overwriteLine(t.drawLine({0, 0, 0}, {2, 0, 0}));
        CHECK_EQ(t.aliveEdgeCount(), 3);
        CHECK(t.findVertex({1, 0, 0}) != kNone);
        // Over a face's side split in two: one side again, the face intact.
        Mesh f;
        rect(f, 0, 0, 2, 1);
        f.drawLine({1, 0, 0}, {1, 0.5, 0}); // splits the bottom side at (1, 0)...
        f.eraseEdge(f.findEdge(f.findVertex({1, 0, 0}), f.findVertex({1, 0.5, 0})), true); // ...and goes again
        f.removeOrphanVertices();
        const int edgesBefore = f.aliveEdgeCount();
        f.overwriteLine(f.drawLine({0, 0, 0}, {2, 0, 0}));
        CHECK_EQ(f.aliveFaceCount(), 1);
        CHECK(f.aliveEdgeCount() <= edgesBefore);
        CHECK(std::fabs(totalArea(f) - 2) < 1e-9);
    });

    test("slicer: pieces to fit a build plate, with connectors", [&] {
        PrimitiveParams bp;
        bp.kind = PrimitiveKind::Box;
        bp.width = 0.5;
        bp.depth = 0.3;
        bp.height = 0.25;
        Mesh box;
        buildPrimitive(bp, box);
        const double v0 = solidVolume(box);
        for (int conn = 0; conn <= SlicerParams::Ribs; ++conn) {
            Document d;
            d.state.mesh = box;
            Selection sel;
            for (Id f = 0; f < (Id)box.faces.size(); ++f)
                if (box.faces[f].alive) sel.faces.insert(f);
            SlicerParams p;
            p.size = Vec3(0.2, 0.2, 0.2);
            p.connector = (SlicerParams::Connector)conn;
            p.connectorSize = 0.02;
            p.connectorLength = 0.015;
            p.margin = 0.005;
            p.clearance = 0.0005;
            SlicerResult r;
            std::string err;
            CHECK(sliceSelection(d.state, sel, p, &r, &err));
            CHECK(r.nx == 3 && r.ny == 2 && r.nz == 2);
            CHECK_EQ(r.pieces, 12);
            CHECK_EQ((int)sel.instances.size(), 12);
            CHECK_EQ(d.state.mesh.aliveFaceCount(), 0); // the original went
            double v = 0;
            int solids = 0;
            for (Id i : sel.instances) {
                const Mesh& pm = d.state.defs[d.state.instances[i].def].mesh;
                v += solidVolume(pm);
                solids += isSolid(pm) ? 1 : 0;
                // Every piece fits the build volume (pegs stand out by their length).
                Vec3 mn, mx;
                bool any;
                pm.bounds(mn, mx, any);
                for (int k = 0; k < 3; ++k) CHECK(mx[k] - mn[k] <= 0.2 + p.connectorLength + 1e-9);
            }
            CHECK_EQ(solids, 12);
            if (conn == 0) {
                CHECK(std::fabs(v - v0) < 1e-12);
                CHECK_EQ(r.connectors, 0);
            } else {
                CHECK(r.connectors >= 12);
                // Pegs in, sockets out: only the clearance is lost.
                CHECK(v < v0 && v > v0 * 0.99);
            }
        }
        // A sphere: every piece still a closed solid, nothing lost.
        PrimitiveParams sp;
        sp.kind = PrimitiveKind::Sphere;
        sp.radius = 0.25;
        Mesh ball;
        buildPrimitive(sp, ball);
        Document d;
        d.state.mesh = ball;
        Selection sel;
        for (Id f = 0; f < (Id)ball.faces.size(); ++f)
            if (ball.faces[f].alive) sel.faces.insert(f);
        SlicerParams p;
        p.size = Vec3(0.2, 0.2, 0.2);
        SlicerResult r;
        CHECK(sliceSelection(d.state, sel, p, &r));
        CHECK_EQ(r.pieces, 27);
        double v = 0;
        for (Id i : sel.instances) v += solidVolume(d.state.defs[d.state.instances[i].def].mesh);
        CHECK(std::fabs(v - solidVolume(ball)) < 1e-9);
        // An open sheet is refused, nothing changed.
        Document o;
        rect(o.state.mesh, 0, 0, 1, 1);
        Selection os;
        os.faces.insert(onlyFace(o.state.mesh));
        std::string err;
        CHECK(!sliceSelection(o.state, os, p, nullptr, &err));
        CHECK(err.find("closed") != std::string::npos);
        CHECK_EQ(o.state.mesh.aliveFaceCount(), 1);
    });

    test("cutting a sculpted solid: warped quads, cuts right by its corners", [&] {
        // A fine sphere with every corner pushed in or out a little, as a
        // sculpted or imported model is: its quads are not flat. Volumes are
        // compared loosely: a bent quad's depends on the diagonal it is split
        // along.
        PrimitiveParams sp;
        sp.kind = PrimitiveKind::Sphere;
        sp.radius = 0.1;
        sp.segments = 48;
        sp.rings = 24;
        Mesh ball;
        buildPrimitive(sp, ball);
        uint32_t seed = 12345;
        auto rnd = [&] {
            seed = seed * 1664525u + 1013904223u;
            return (seed >> 8) / double(1 << 24) * 2 - 1;
        };
        const Vec3 centre(0, 0, 0.1);
        for (Vertex& v : ball.vertices)
            if (v.alive) v.p = centre + (v.p - centre) * (1 + rnd() * 0.003); // up to 0.3 mm
        for (Id f = 0; f < (Id)ball.faces.size(); ++f)
            if (ball.faces[f].alive) ball.recomputeNormal(f);
        ball.markGeometryMoved();
        CHECK(isSolid(ball));
        const double v0 = solidVolume(ball);
        int warped = 0;
        for (Id f = 0; f < (Id)ball.faces.size(); ++f) {
            if (!ball.faces[f].alive) continue;
            const Plane P = ball.facePlane(f);
            double w = 0;
            for (Id v : ball.faceVertices(f)) w = std::max(w, std::fabs(P.distance(ball.pos(v))));
            warped += w > kTol;
        }
        CHECK(warped > 500);
        auto box = [](const Vec3& lo, const Vec3& hi) {
            PrimitiveParams bp;
            bp.kind = PrimitiveKind::Box;
            bp.width = hi.x - lo.x;
            bp.depth = hi.y - lo.y;
            bp.height = hi.z - lo.z;
            Mesh b;
            buildPrimitive(bp, b);
            const Vec3 at((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z);
            for (Vertex& v : b.vertices) v.p = v.p + at;
            for (Id f = 0; f < (Id)b.faces.size(); ++f)
                if (b.faces[f].alive) b.recomputeNormal(f);
            b.markGeometryMoved();
            return b;
        };
        // Planes across it, and planes passing a corner at a hair's distance
        // (inside, at and just beyond the tolerance).
        std::vector<std::pair<int, double>> planes;
        for (int a = 0; a < 3; ++a)
            for (int k = 1; k < 8; ++k) planes.push_back({a, (a == 2 ? 0.0 : -0.1) + k * 0.2 / 8 + 0.0013 * k});
        for (Id v : {Id(100), Id(333), Id(611)})
            for (double off : {0.0, 5e-6, -9e-6, 1.6e-5, -3e-5})
                planes.push_back({int(v % 3), ball.pos(v)[int(v % 3)] + off});
        int clean = 0;
        for (auto [a, c] : planes) {
            Vec3 lo(-1, -1, -1), hi(1, 1, 1);
            lo[a] = c;
            Mesh below, above, unused;
            std::string err;
            const bool ok = splitMeshes(ball, box(lo, hi), below, above, unused, &err);
            std::string why;
            const bool good = ok && isSolid(below, &why) && isSolid(above, &why) &&
                              std::fabs(solidVolume(below) + solidVolume(above) - v0) < v0 * 1e-4;
            if (!good)
                std::printf("    cut %c = %.6f: %s (volume %.9f of %.9f)\n", "xyz"[a], c, ok ? why.c_str() : err.c_str(),
                            solidVolume(below) + solidVolume(above), v0);
            clean += good;
        }
        CHECK_EQ(clean, (int)planes.size());
        // And the Slicer: every piece a closed solid, nothing lost.
        Document d;
        d.state.mesh = ball;
        Selection sel;
        for (Id f = 0; f < (Id)ball.faces.size(); ++f)
            if (ball.faces[f].alive) sel.faces.insert(f);
        SlicerParams p;
        p.size = Vec3(0.07, 0.07, 0.07);
        SlicerResult r;
        std::string err;
        CHECK(sliceSelection(d.state, sel, p, &r, &err));
        CHECK_EQ(r.pieces, 27);
        double v = 0;
        int solids = 0;
        for (Id i : sel.instances) {
            const Mesh& pm = d.state.defs[d.state.instances[i].def].mesh;
            v += solidVolume(pm);
            solids += isSolid(pm);
        }
        CHECK_EQ(solids, r.pieces);
        // Many cuts flatten many bent quads, each along its own diagonal.
        CHECK(std::fabs(v - v0) < v0 * 1e-3);
    });

    test("triangulating a face with holes lined up on one height", [&] {
        // Square holes whose corners share x and y with each other: the
        // triangles must cover exactly the face, wherever it lies.
        for (double shift : {0.0, -0.2, 0.37, 5.0}) {
            std::vector<std::vector<Vec2>> loops = {{{0, 0.2}, {-0.2, 0.2}, {-0.2, 0}, {0, 0}}};
            for (auto [cx, cy] : {std::pair{-0.1845, 0.0155}, {-0.0155, 0.0155}, {-0.1845, 0.1845}}) {
                loops.push_back({{cx + 0.01, cy - 0.01}, {cx - 0.01, cy - 0.01}, {cx - 0.01, cy + 0.01}, {cx + 0.01, cy + 0.01}});
            }
            for (auto& L : loops)
                for (Vec2& q : L) q.x += shift, q.y += shift;
            std::vector<Vec2> flat;
            for (auto& L : loops) flat.insert(flat.end(), L.begin(), L.end());
            double area = 0;
            for (const auto& t : triangulatePolygon(loops)) area += std::fabs((flat[t[1]] - flat[t[0]]).cross(flat[t[2]] - flat[t[0]])) / 2;
            CHECK(std::fabs(area - (0.04 - 3 * 0.0004)) < 1e-12);
        }
    });

    test("round corners of a rectangle (2D)", [&] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        std::set<Id> all = edgesWhere(m, [](const Vec3&, const Vec3&) { return true; });
        std::string err;
        CHECK(roundCorners(m, all, 0.1, 6, &err));
        CHECK_EQ(m.aliveFaceCount(), 1);
        CHECK_EQ(m.aliveEdgeCount(), 4 + 4 * 6);
        CHECK(std::fabs(totalArea(m) - (2 - 4 * cornerLoss(0.1, 6))) < 1e-9);
        // The rounded outline can still be extruded.
        m.pushPull(onlyFace(m), -0.5);
        CHECK(watertight(m));
    });

    test("round one edge of a cube", [&] {
        Mesh m;
        unitCube(m);
        std::set<Id> top = edgesWhere(m, [](const Vec3& a, const Vec3& b) {
            return a.z > 0.99 && b.z > 0.99 && a.y < 0.01 && b.y < 0.01;
        });
        CHECK_EQ((int)top.size(), 1);
        std::string err;
        CHECK(roundCorners(m, top, 0.2, 4, &err));
        CHECK(watertight(m));
        CHECK_EQ(m.aliveFaceCount(), 6 + 4);
        CHECK(std::fabs(volume(m) - (1 - cornerLoss(0.2, 4))) < 1e-9);
    });

    test("round the four top edges of a cube (mitred corners)", [&] {
        Mesh m;
        unitCube(m);
        std::set<Id> top = edgesWhere(m, [](const Vec3& a, const Vec3& b) { return a.z > 0.99 && b.z > 0.99; });
        CHECK_EQ((int)top.size(), 4);
        std::string err;
        CHECK(roundCorners(m, top, 0.25, 5, &err));
        CHECK(watertight(m));
        CHECK(volume(m) < 1 - 4 * 0.75 * cornerLoss(0.25, 5) + 1e-9);
    });

    test("round all edges of a cube (spherical corners)", [&] {
        Mesh m;
        unitCube(m);
        std::set<Id> all = edgesWhere(m, [](const Vec3&, const Vec3&) { return true; });
        std::string err;
        CHECK(roundCorners(m, all, 0.2, 4, &err));
        CHECK(watertight(m));
        Vec3 c(0.5, 0.5, 0.5);
        for (Id g = 0; g < (Id)m.faces.size(); ++g)
            if (m.faces[g].alive) CHECK(m.faces[g].normal.dot(m.faceInteriorPoint(g) - c) > 0);
        // Facets cut slightly inside the true rounding; with more segments the
        // volume converges to that of the exactly rounded cube.
        double exact = 1 - 12 * 0.6 * (0.2 * 0.2 - kPi * 0.04 / 4) - 8 * (0.008 - kPi * 0.008 / 6);
        CHECK(volume(m) < exact);
        Mesh fine;
        unitCube(fine);
        CHECK(roundCorners(fine, edgesWhere(fine, [](const Vec3&, const Vec3&) { return true; }), 0.2, 16, &err));
        CHECK(watertight(fine));
        CHECK(std::fabs(volume(fine) - exact) < 1e-3);
    });

    test("round corners rejects a radius that is too large", [&] {
        Mesh m;
        unitCube(m);
        std::set<Id> all = edgesWhere(m, [](const Vec3&, const Vec3&) { return true; });
        std::string err;
        int faces = m.aliveFaceCount();
        CHECK(!roundCorners(m, all, 0.6, 4, &err));
        CHECK(!err.empty());
        CHECK_EQ(m.aliveFaceCount(), faces);
    });

    // Face whose outer loop has exactly these corners.
    auto faceWith = [](const Mesh& m, size_t corners, double area) {
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].outer.size() == corners && std::fabs(m.faceArea(f) - area) < 1e-9) return f;
        return kNone;
    };
    auto pathEdges = [](const std::vector<Id>& es) { return std::set<Id>(es.begin(), es.end()); };

    test("follow me: profile along a line makes a beam", [&] {
        Mesh m;
        m.drawPolyline({{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}}, true);
        Id prof = faceWith(m, 4, 1.0);
        CHECK(prof != kNone);
        std::vector<Id> path = m.drawLine({0, 0, 0}, {3, 0, 0});
        std::string err;
        CHECK(followMe(m, prof, pathEdges(path), &err));
        CHECK(watertight(m));
        CHECK_EQ(m.aliveFaceCount(), 6);
        CHECK(std::fabs(volume(m) - 3) < 1e-9);
    });

    test("follow me: mitred L-shaped path", [&] {
        Mesh m;
        m.drawPolyline({{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}}, true);
        Id prof = faceWith(m, 4, 1.0);
        std::vector<Id> path = m.drawPolyline({{0, 0, 0}, {3, 0, 0}, {3, 3, 0}}, false);
        std::string err;
        CHECK(followMe(m, prof, pathEdges(path), &err));
        CHECK(watertight(m));
        // Pappus for mitred prisms: area x length of the centroid's path.
        CHECK(std::fabs(volume(m) - 5) < 1e-9);
    });

    test("follow me: hollow pipe around a corner", [&] {
        Mesh m;
        auto ring = [](double r) {
            std::vector<Vec3> p;
            for (int i = 0; i < 24; ++i) p.push_back({0, 2 + r * std::cos(i * 2 * kPi / 24), 2 + r * std::sin(i * 2 * kPi / 24)});
            return p;
        };
        m.drawPolyline(ring(0.5), true, m.newCurveId());
        m.drawPolyline(ring(0.3), true, m.newCurveId());
        Id prof = kNone;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive) continue;
            if (m.faces[f].holes.size() == 1) prof = f;
            else m.eraseFace(f); // the inner disk: the pipe is hollow
        }
        CHECK(prof != kNone);
        double area = m.faceArea(prof);
        std::vector<Id> path = m.drawPolyline({{0, 2, 2}, {4, 2, 2}, {4, 6, 2}}, false);
        std::string err;
        CHECK(followMe(m, prof, pathEdges(path), &err));
        CHECK(watertight(m));
        CHECK(std::fabs(volume(m) - area * 8) < 1e-9);
        int soft = 0;
        for (const Edge& e : m.edges)
            if (e.alive && e.soft) ++soft;
        CHECK_EQ(soft, 2 * 24 * 2); // along both segments, outer and inner wall
    });

    test("follow me: profile around a circle (lathe)", [&] {
        Mesh m;
        m.drawPolyline({{1, 0, 0}, {2, 0, 0}, {2, 0, 1}, {1, 0, 1}}, true);
        Id prof = faceWith(m, 4, 1.0);
        CHECK(prof != kNone);
        std::vector<Vec3> c;
        for (int i = 0; i < 24; ++i) c.push_back({1.5 * std::cos(i * 2 * kPi / 24), 1.5 * std::sin(i * 2 * kPi / 24), -1});
        std::vector<Id> path = m.drawPolyline(c, true, m.newCurveId());
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (f != prof && m.faces[f].alive) m.eraseFace(f); // the circle's own disk
        std::string err;
        CHECK(followMe(m, prof, pathEdges(path), &err));
        CHECK(watertight(m));
        CHECK_EQ(m.aliveFaceCount(), 24 * 4);
        // Each profile point keeps its corner radius: a 24-gon ring, radius 1..2, height 1.
        CHECK(std::fabs(volume(m) - 24 * 0.5 * std::sin(2 * kPi / 24) * (4 - 1)) < 1e-9);
    });

    test("follow me: edge chain follows a polyline", [&] {
        Mesh m;
        std::vector<Id> path = m.drawPolyline({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}, false);
        CHECK_EQ((int)edgeChain(m, path[1]).size(), 3);
    });

    // Synthetic image: value 1 where inside(x, y) (pixel centres), else 0.
    auto makeImage = [](int w, int h, const std::function<bool(double, double)>& inside) {
        ScalarImage img;
        img.width = w;
        img.height = h;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) img.values.push_back(inside(x + 0.5, y + 0.5) ? 1.f : 0.f);
        return img;
    };
    auto loopArea = [](const std::vector<Vec2>& L) {
        return std::fabs(signedArea2D((int)L.size(), [&](int i) { return L[i]; }));
    };

    test("trace image: disc contour", [&] {
        ScalarImage img = makeImage(64, 64, [](double x, double y) { return std::hypot(x - 32, y - 32) < 20; });
        TraceOptions opt;
        auto loops = traceContours(img, opt);
        CHECK_EQ((int)loops.size(), 1);
        if (!loops.empty()) CHECK(std::fabs(loopArea(loops[0]) - kPi * 400) < 0.03 * kPi * 400);
    });

    test("trace image: ring gives outer and inner contour, specks dropped", [&] {
        ScalarImage img = makeImage(64, 64, [](double x, double y) {
            double r = std::hypot(x - 32, y - 32);
            return (r < 25 && r > 12) || (std::fabs(x - 2) < 1 && std::fabs(y - 2) < 1);
        });
        TraceOptions opt;
        CHECK_EQ((int)traceContours(img, opt).size(), 2);
    });

    test("trace image: shape touching the border closes along it", [&] {
        ScalarImage img = makeImage(40, 20, [](double x, double) { return x < 20; });
        TraceOptions opt;
        auto loops = traceContours(img, opt);
        CHECK_EQ((int)loops.size(), 1);
        if (!loops.empty()) CHECK(std::fabs(loopArea(loops[0]) - 20 * 20) < 1e-6);
    });

    test("trace image: cut out an alpha shape from an image plane", [&] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        Id f = onlyFace(m);
        bool front = m.faces[f].normal.z > 0;
        TexMap map = fitTextureToFace(m, f, front);
        // A square with a square hole, in a 200 x 100 image of the 2 x 1 face.
        ScalarImage img = makeImage(200, 100, [](double x, double y) {
            bool outer = x > 20 && x < 80 && y > 20 && y < 80;
            bool hole = x > 40 && x < 60 && y > 40 && y < 60;
            return outer && !hole;
        });
        TraceOptions opt;
        std::string err;
        CHECK(traceImageOnFace(m, f, map, img, opt, &err));
        CHECK_EQ(m.aliveFaceCount(), 1);
        Id g = onlyFace(m);
        CHECK(g != kNone && m.faces[g].holes.size() == 1);
        CHECK(std::fabs(totalArea(m) - (0.6 * 0.6 - 0.2 * 0.2)) < 1e-6);
        CHECK_EQ(m.aliveEdgeCount(), 8);
        // Keeping the background splits the face instead.
        Mesh k;
        rect(k, 0, 0, 2, 1);
        opt.removeBackground = false;
        CHECK(traceImageOnFace(k, onlyFace(k), map, img, opt, &err));
        CHECK_EQ(k.aliveFaceCount(), 3);
        CHECK(std::fabs(totalArea(k) - 2) < 1e-6);
    });

    test("trace image: traced curves push/pull with smooth sides, corners stay sharp", [&] {
        auto traceAndPull = [&](const std::function<bool(double, double)>& shape) {
            Mesh m;
            rect(m, 0, 0, 1, 1);
            Id f = onlyFace(m);
            TexMap map = fitTextureToFace(m, f, m.faces[f].normal.z > 0);
            std::string err;
            traceImageOnFace(m, f, map, makeImage(100, 100, shape), TraceOptions(), &err);
            Id g = onlyFace(m);
            m.pushPull(g, m.faces[g].normal.z < 0 ? -0.2 : 0.2);
            int soft = 0, vertical = 0;
            for (const Edge& e : m.edges) {
                if (!e.alive || std::fabs(m.pos(e.v[0]).z - m.pos(e.v[1]).z) < 0.1) continue;
                ++vertical;
                if (e.soft) ++soft;
            }
            return std::make_pair(soft, vertical);
        };
        auto disc = traceAndPull([](double x, double y) { return std::hypot(x - 50, y - 50) < 35; });
        CHECK(disc.second > 8 && disc.first == disc.second);
        auto square = traceAndPull([](double x, double y) { return x > 20 && x < 80 && y > 20 && y < 80; });
        CHECK_EQ(square.second, 4);
        CHECK_EQ(square.first, 0);
    });

    test("circle push/pull has soft sides", [] {
        Mesh m;
        std::vector<Vec3> pts;
        for (int i = 0; i < 24; ++i) pts.push_back({std::cos(i * 2 * kPi / 24), std::sin(i * 2 * kPi / 24), 0});
        Id c = m.newCurveId();
        m.drawPolyline(pts, true, c);
        CHECK_EQ(m.aliveFaceCount(), 1);
        m.pushPull(onlyFace(m), -1);
        CHECK_EQ(m.aliveFaceCount(), 26);
        int soft = 0;
        for (const Edge& e : m.edges)
            if (e.alive && e.soft) ++soft;
        CHECK_EQ(soft, 24);
    });

    test("12 edges of a cube create 6 faces", [] {
        Mesh m;
        Vec3 p[8] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        int E[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        for (auto& e : E) m.drawLine(p[e[0]], p[e[1]]);
        CHECK_EQ(m.aliveFaceCount(), 6);
        CHECK_EQ(m.aliveEdgeCount(), 12);
    });

    test("move vertices welds", [] {
        Mesh m;
        rect(m, 0, 0, 1, 1);
        rect(m, 2, 0, 3, 1);
        std::set<Id> vs;
        for (Id v = 0; v < (Id)m.vertices.size(); ++v)
            if (m.vertices[v].alive && m.vertices[v].p.x > 1.5) vs.insert(v);
        m.transformVertices(vs, Mat4::translation({-1, 0, 0}));
        CHECK_EQ(m.aliveVertexCount(), 6);
        CHECK_EQ(m.aliveEdgeCount(), 7);
        CHECK_EQ(m.aliveFaceCount(), 2);
    });

    test("duplicate and translate", [] {
        Mesh m;
        rect(m, 0, 0, 1, 1);
        std::set<Id> nf, ne, nv;
        m.duplicate({onlyFace(m)}, {}, nf, ne, nv);
        m.transformVertices(nv, Mat4::translation({0, 0, 2}));
        CHECK_EQ(m.aliveFaceCount(), 2);
        CHECK_EQ(m.aliveEdgeCount(), 8);
    });

    test("compact keeps topology", [] {
        Mesh m;
        rect(m, 0, 0, 2, 1);
        auto e = m.drawLine({1, 0, 0}, {1, 1, 0});
        m.eraseEdge(e[0], true);
        m.compact();
        CHECK_EQ((int)m.faces.size(), 1);
        CHECK_EQ((int)m.edges.size(), 4);
        CHECK_EQ((int)m.vertices.size(), 4);
        m.drawLine({1, 0, 0}, {1, 1, 0});
        CHECK_EQ(m.aliveFaceCount(), 2);
    });

    test("vertical face", [] {
        Mesh m;
        m.drawPolyline({{0, 0, 0}, {2, 0, 0}, {2, 0, 3}, {0, 0, 3}}, true);
        CHECK_EQ(m.aliveFaceCount(), 1);
        m.drawLine({0.5, 0, 0}, {0.5, 0, 2});
        m.drawLine({0.5, 0, 2}, {1.5, 0, 2});
        m.drawLine({1.5, 0, 2}, {1.5, 0, 0});
        CHECK_EQ(m.aliveFaceCount(), 2); // door opening split
        CHECK(std::fabs(totalArea(m) - 6.0) < 1e-9);
    });

    test("undo/redo", [] {
        Document d;
        d.beginOp("Rect");
        rect(d.mesh(), 0, 0, 1, 1);
        d.commitOp();
        CHECK_EQ(d.mesh().aliveFaceCount(), 1);
        d.undo();
        CHECK_EQ(d.mesh().aliveFaceCount(), 0);
        d.redo();
        CHECK_EQ(d.mesh().aliveFaceCount(), 1);
        d.beginOp("x");
        d.mesh().eraseFace(onlyFace(d.mesh()));
        d.cancelOp();
        CHECK_EQ(d.mesh().aliveFaceCount(), 1);
    });

    // A 1x1x1 box at (x, y, 0) in the top-level mesh.
    auto box = [](Document& d, double x, double y) {
        Mesh& m = d.mesh();
        rect(m, x, y, x + 1, y + 1);
        Id f = kNone;
        for (Id i = 0; i < (Id)m.faces.size(); ++i)
            if (m.faces[i].alive && m.pointInFace(i, Vec3(x + 0.5, y + 0.5, 0))) f = i;
        if (m.faces[f].normal.z < 0) m.reverseFace(f);
        m.pushPull(f, 1.0);
    };
    auto selectAllGeometry = [](Document& d) {
        Selection s;
        for (Id f = 0; f < (Id)d.mesh().faces.size(); ++f)
            if (d.mesh().faces[f].alive) s.faces.insert(f);
        for (Id e = 0; e < (Id)d.mesh().edges.size(); ++e)
            if (d.mesh().edges[e].alive) s.edges.insert(e);
        return s;
    };

    test("the selection as a model of its own (Copy, Export Selection)", [&] {
        Document d;
        box(d, 2, 3); // a component of its own...
        const Id inst = makeComponent(d.state, selectAllGeometry(d), "Box");
        CHECK(inst != kNone);
        rect(d.mesh(), 5, 0, 6, 1); // ...and two loose squares
        rect(d.mesh(), 8, 0, 9, 1);
        Material red, blue, unused;
        red.name = "Red";
        blue.name = "Blue";
        unused.name = "Unused";
        const Id mUnused = d.addMaterial(unused), mRed = d.addMaterial(red), mBlue = d.addMaterial(blue);
        (void)mUnused;
        Id first = kNone, second = kNone;
        for (Id f = 0; f < (Id)d.mesh().faces.size(); ++f)
            if (d.mesh().faces[f].alive) (d.mesh().faceInteriorPoint(f).x < 7 ? first : second) = f;
        d.mesh().faces[first].front.material = mRed;
        d.mesh().faces[second].front.material = mBlue;

        Selection sel;
        sel.faces = {first};
        ModelState part = extractSelection(d.state, sel);
        CHECK_EQ(part.mesh.aliveFaceCount(), 1);
        CHECK_EQ(part.mesh.aliveEdgeCount(), 4);
        CHECK(part.instances.empty() && part.defs.empty());
        CHECK_EQ((int)part.materials.size(), 1);
        CHECK(part.materials.size() == 1 && part.materials[0].name == "Red" && part.mesh.faces[0].front.material == 0);
        Vec3 mn, mx;
        bool any;
        part.mesh.bounds(mn, mx, any);
        CHECK(any && std::fabs(mn.x - 5) < 1e-9 && std::fabs(mx.x - 6) < 1e-9); // stays where it was

        sel.instances = {inst};
        part = extractSelection(d.state, sel);
        CHECK_EQ((int)part.instances.size(), 1);
        CHECK_EQ((int)part.defs.size(), 1);
        CHECK(part.defs.size() == 1 && part.defs[0].mesh.aliveFaceCount() == 6);
        CHECK_EQ(part.mesh.aliveFaceCount(), 1);
        CHECK_EQ(flattenModel(part).aliveFaceCount(), 7);
        // The model itself is untouched.
        CHECK_EQ(d.mesh().aliveFaceCount(), 2);
        CHECK_EQ((int)d.state.materials.size(), 3);
    });

    test("make component moves geometry into a definition", [&] {
        Document d;
        box(d, 2, 3);
        CHECK_EQ(d.mesh().aliveFaceCount(), 6);
        Id inst = makeComponent(d.state, selectAllGeometry(d), "Box");
        CHECK(inst != kNone);
        CHECK_EQ(d.state.mesh.aliveFaceCount(), 0);
        CHECK_EQ(d.state.mesh.aliveEdgeCount(), 0);
        CHECK_EQ((int)d.state.defs.size(), 1);
        CHECK_EQ(d.state.defs[0].mesh.aliveFaceCount(), 6);
        CHECK(d.state.defs[0].name == "Box");
        // Axes at the bounding box minimum; world bounds unchanged.
        Vec3 mn, mx;
        CHECK(instanceBounds(d.state, inst, mn, mx));
        CHECK(mn.nearlyEquals(Vec3(2, 3, 0)) && mx.nearlyEquals(Vec3(3, 4, 1)));
        Vec3 lmn, lmx;
        bool any;
        d.state.defs[0].mesh.bounds(lmn, lmx, any);
        CHECK(lmn.nearlyEquals(Vec3(0, 0, 0)));
    });

    test("make component of part keeps the rest intact", [&] {
        Document d;
        box(d, 0, 0);
        Selection s;
        for (Id f = 0; f < (Id)d.mesh().faces.size(); ++f)
            if (d.mesh().faces[f].alive && d.mesh().faces[f].normal.z > 0.9) s.faces.insert(f);
        CHECK_EQ((int)s.faces.size(), 1);
        makeComponent(d.state, s, "Lid");
        CHECK_EQ(d.state.mesh.aliveFaceCount(), 5);
        CHECK_EQ(d.state.mesh.aliveEdgeCount(), 12); // the top rim still bounds the sides
        CHECK_EQ(d.state.defs[0].mesh.aliveFaceCount(), 1);
    });

    test("editing a component changes every instance", [&] {
        Document d;
        box(d, 0, 0);
        Id a = makeComponent(d.state, selectAllGeometry(d), "Box");
        Id b = cloneInstance(d.state, a);
        d.state.instances[b].xf = Mat4::translation(Vec3(5, 0, 0)) * Mat4::rotation(Vec3(0, 0, 1), kPi / 2) *
                                  d.state.instances[b].xf;
        CHECK_EQ(instanceCount(d.state, 0), 2);
        Vec3 bmn, bmx;
        instanceBounds(d.state, b, bmn, bmx);

        d.openComponent(b);
        CHECK(d.editingComponent());
        // The open definition is in b's world coordinates.
        Vec3 mn, mx;
        bool any;
        d.mesh().bounds(mn, mx, any);
        CHECK(mn.nearlyEquals(bmn) && mx.nearlyEquals(bmx));
        // Other instance drawn relative to the open one stays where it was.
        Vec3 amn, amx;
        instanceBounds(d.state, a, amn, amx);
        CHECK(amn.nearlyEquals(Vec3(0, 0, 0), 1e-9) && amx.nearlyEquals(Vec3(1, 1, 1), 1e-9));

        // Push the top face of the open copy up by 1.
        d.beginOp("Push/Pull");
        Mesh& m = d.mesh();
        Id top = kNone;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].normal.z > 0.9) top = f;
        m.pushPull(top, 1.0);
        d.commitOp();
        instanceBounds(d.state, a, amn, amx);
        CHECK(std::fabs(amx.z - 2) < 1e-9); // the other copy grew too

        d.closeComponent();
        CHECK(!d.editingComponent());
        CHECK(d.selection.instances.count(b));
        instanceBounds(d.state, b, bmn, bmx);
        CHECK(std::fabs(bmx.z - 2) < 1e-9 && std::fabs(bmn.x - 4) < 1e-9);
        d.state.defs[0].mesh.bounds(mn, mx, any);
        CHECK(mn.nearlyEquals(Vec3(0, 0, 0), 1e-9) && mx.nearlyEquals(Vec3(1, 1, 2), 1e-9));

        // Undo the push/pull: back inside the component, then out again.
        CHECK(d.undo());
        CHECK(d.editingComponent());
        d.closeComponent();
        instanceBounds(d.state, a, amn, amx);
        CHECK(std::fabs(amx.z - 1) < 1e-9);
    });

    test("make unique and explode", [&] {
        Document d;
        box(d, 0, 0);
        Id a = makeComponent(d.state, selectAllGeometry(d), "Box");
        Id b = cloneInstance(d.state, a);
        Id c = cloneInstance(d.state, a);
        makeUnique(d.state, {b});
        CHECK_EQ((int)d.state.defs.size(), 2);
        CHECK(d.state.instances[b].def == 1 && d.state.instances[a].def == 0 && d.state.instances[c].def == 0);
        CHECK(d.state.defs[1].name != d.state.defs[0].name);
        CHECK(d.state.defs[1].uid != d.state.defs[0].uid);
        makeUnique(d.state, {b}); // already unique
        CHECK_EQ((int)d.state.defs.size(), 2);

        d.state.instances[c].xf = Mat4::translation(Vec3(3, 0, 0)) * d.state.instances[c].xf;
        Selection out;
        explodeInstance(d.state, c, &out);
        CHECK(!d.state.instances[c].alive);
        CHECK_EQ(d.state.mesh.aliveFaceCount(), 6);
        CHECK_EQ((int)out.faces.size(), 6);
        Vec3 mn, mx;
        bool any;
        d.state.mesh.bounds(mn, mx, any);
        CHECK(mn.nearlyEquals(Vec3(3, 0, 0), 1e-9) && mx.nearlyEquals(Vec3(4, 1, 1), 1e-9));
        CHECK_EQ(instanceCount(d.state, 0), 1);
    });

    test("mirrored instance keeps faces outward", [&] {
        Document d;
        box(d, 0, 0);
        Id a = makeComponent(d.state, selectAllGeometry(d), "Box");
        d.state.instances[a].xf = Mat4::scale(Vec3(-1, 1, 1)) * d.state.instances[a].xf;
        d.openComponent(a);
        const Mesh& m = d.mesh();
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive) continue;
            Vec3 c = m.faceInteriorPoint(f);
            CHECK(m.faces[f].normal.dot(c - Vec3(-0.5, 0.5, 0.5)) > 0);
        }
        d.closeComponent();
        Mesh flat = flattenModel(d.state);
        for (Id f = 0; f < (Id)flat.faces.size(); ++f) {
            if (!flat.faces[f].alive) continue;
            CHECK(flat.faces[f].normal.dot(flat.faceInteriorPoint(f) - Vec3(-0.5, 0.5, 0.5)) > 0);
        }
    });

    test("units", [] {
        Units u;
        double m;
        CHECK(u.parseLength("1500", m) && std::fabs(m - 1.5) < 1e-12);
        CHECK(u.parseLength("1.5m", m) && std::fabs(m - 1.5) < 1e-12);
        CHECK(u.parseLength("150cm", m) && std::fabs(m - 1.5) < 1e-12);
        CHECK(u.parseLength("2,5m", m) && std::fabs(m - 2.5) < 1e-12);
        CHECK(u.parseLength("5'6\"", m) && std::fabs(m - 66 * 0.0254) < 1e-12);
        CHECK(u.parseLength("12\"", m) && std::fabs(m - 0.3048) < 1e-12);
        CHECK(!u.parseLength("abc", m));
        CHECK(u.format(1.5) == "1500mm");
    });

    test("terrain falloff", [] {
        CHECK(std::fabs(terrainFalloff(0, 1, 0) - 1) < 1e-12);
        CHECK(terrainFalloff(1, 1, 0.5) == 0);
        CHECK(std::fabs(terrainFalloff(0.4, 1, 0.5) - 1) < 1e-12);
        CHECK(terrainFalloff(0.7, 1, 0.5) > 0 && terrainFalloff(0.7, 1, 0.5) < 1);
        CHECK(terrainFalloff(0.6, 1, 0) > terrainFalloff(0.8, 1, 0));
    });

    test("triangulate face keeps area and orientation", [] {
        Mesh m;
        rect(m, 0, 0, 4, 4);
        rect(m, 1, 1, 2, 2);
        Id outer = kNone;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && !m.faces[f].holes.empty()) outer = f;
        CHECK(outer != kNone);
        Vec3 n = m.faces[outer].normal;
        auto tris = triangulateFace(m, outer);
        CHECK(tris.size() >= 8);
        double a = 0;
        for (Id t : tris) {
            a += m.faceArea(t);
            CHECK(m.faces[t].outer.size() == 3 && m.faces[t].normal.dot(n) > 0.999);
        }
        CHECK(std::fabs(a - 15.0) < 1e-9);
    });

    test("terrain: collinear boundary points leave no slits", [] {
        Mesh m;
        m.drawPolyline({{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}}, true);
        Id f = onlyFace(m);
        auto tris = triangulateFace(m, f);
        for (Id t : tris) CHECK(m.faceArea(t) > 1e-9);
        CHECK(std::fabs(totalArea(m) - 4.0) < 1e-9);
    });

    test("terrain: mountain on a plane", [] {
        Mesh m;
        rect(m, -5, -5, 5, 5);
        Id f = onlyFace(m);
        const double side = m.faces[f].normal.z; // ground faces point down
        TerrainBrush b;
        b.radius = 2;
        b.force = 0.5;
        b.hardness = 0.3;
        TerrainStroke s(TerrainMode::Raise, b);
        CHECK(s.begin(m, Vec3(0, 0, 0), f, Vec3(0, 0, 1)));
        CHECK(s.direction().z > 0.999);
        for (int i = 0; i < 30; ++i) s.apply(m, Vec3(0, 0, 0), 1.0 / 30);
        s.finish(m, Vec3(0, 0, 0));
        double top = -1, corner = 0;
        for (const Vertex& v : m.vertices) {
            if (!v.alive) continue;
            top = std::max(top, v.p.z);
            if (std::fabs(v.p.x) > 4.99 && std::fabs(v.p.y) > 4.99) corner = std::max(corner, std::fabs(v.p.z));
        }
        CHECK(std::fabs(top - 0.5) < 0.05); // 1 s at 0.5 m/s
        CHECK(std::fabs(corner) < 1e-12);
        int tris = 0;
        double maxEdge = 0;
        for (Id i = 0; i < (Id)m.faces.size(); ++i)
            if (m.faces[i].alive) {
                CHECK(m.faces[i].outer.size() == 3);
                CHECK(m.faces[i].normal.z * side > 0);
                ++tris;
            }
        for (Id e = 0; e < (Id)m.edges.size(); ++e) {
            if (!m.edges[e].alive) continue;
            const Vec3 mid = (m.pos(m.edges[e].v[0]) + m.pos(m.edges[e].v[1])) * 0.5;
            if (Vec3(mid.x, mid.y, 0).length() < 1.5) maxEdge = std::max(maxEdge, m.edgeLength(e));
        }
        CHECK(tris > 100);
        CHECK(maxEdge <= b.detail() + 1e-9);
        // Watertight: every interior edge is shared by exactly two triangles.
        Mesh copy = m;
        int open = 0;
        for (Id e = 0; e < (Id)copy.edges.size(); ++e) {
            if (!copy.edges[e].alive) continue;
            const Vec3 a = copy.pos(copy.edges[e].v[0]), c = copy.pos(copy.edges[e].v[1]);
            bool border = (std::fabs(a.x) > 4.99 && std::fabs(c.x) > 4.99 && std::fabs(a.x - c.x) < 1e-9) ||
                          (std::fabs(a.y) > 4.99 && std::fabs(c.y) > 4.99 && std::fabs(a.y - c.y) < 1e-9);
            if (!border && copy.edgeFaces(e).size() != 2) ++open;
        }
        CHECK_EQ(open, 0);

        // Pit on top of it lowers again; Flatten levels to the start height.
        TerrainStroke pit(TerrainMode::Lower, b);
        Id hitFace = kNone;
        for (Id i = 0; i < (Id)m.faces.size(); ++i)
            if (m.faces[i].alive && m.pointInFace(i, Vec3(3.5, 3.5, 0))) hitFace = i;
        CHECK(hitFace != kNone);
        CHECK(pit.begin(m, Vec3(3.5, 3.5, 0), hitFace, Vec3(0, 0, 1)));
        for (int i = 0; i < 10; ++i) pit.apply(m, Vec3(3.5, 3.5, 0), 0.1);
        double low = 0;
        for (const Vertex& v : m.vertices) if (v.alive) low = std::min(low, v.p.z);
        CHECK(low < -0.3);

        TerrainBrush fb = b;
        fb.radius = 8;
        fb.force = 10;
        TerrainStroke flat(TerrainMode::Flatten, fb);
        Id corner0 = kNone;
        for (Id i = 0; i < (Id)m.faces.size(); ++i)
            if (m.faces[i].alive && m.pointInFace(i, Vec3(-4.9, -4.9, 0))) corner0 = i;
        CHECK(flat.begin(m, Vec3(-4.9, -4.9, 0), corner0, Vec3(0, 0, 1)));
        for (int i = 0; i < 20; ++i) flat.apply(m, Vec3(0, 0, 0), 0.1);
        double dev = 0;
        for (const Vertex& v : m.vertices) if (v.alive) dev = std::max(dev, std::fabs(v.p.z));
        CHECK(dev < 1e-9);
    });

    test("terrain: vertical lock on a slope", [] {
        Mesh m;
        m.drawPolyline({{0, 0, 0}, {10, 0, 0}, {10, 10, 5}, {0, 10, 5}}, true);
        Id f = onlyFace(m);
        TerrainBrush b;
        b.radius = 2;
        b.force = 1;
        TerrainStroke s(TerrainMode::Raise, b);
        const Vec3 hit(5, 5, 2.5);
        CHECK(s.begin(m, hit, f, Vec3(0, 0, 1)));
        CHECK(std::fabs(s.direction().y) > 0.1); // follows the slope by default
        s.setDirection(terrainVertical(s.direction()));
        CHECK(s.direction().z > 0.999);
        std::vector<Vec3> before;
        for (const Vertex& v : m.vertices) before.push_back(v.p);
        s.apply(m, hit, 0.5);
        bool xyFixed = true, rose = false;
        for (size_t i = 0; i < before.size(); ++i) {
            const Vec3 d = m.vertices[i].p - before[i];
            xyFixed = xyFixed && std::fabs(d.x) < 1e-12 && std::fabs(d.y) < 1e-12;
            rose = rose || d.z > 0.4;
        }
        CHECK(xyFixed);
        CHECK(rose);
    });

    test("terrain: texture stays continuous across sculpted triangles", [] {
        // UVs of each shared vertex must agree between the faces on both sides
        // of every edge (front and back), otherwise the texture shows seams.
        auto maxSeam = [](const Mesh& m) {
            Material mat;
            mat.texture.worldWidth = 0.5;
            mat.texture.worldHeight = 0.5;
            double worst = 0;
            for (Id e = 0; e < (Id)m.edges.size(); ++e) {
                if (!m.edges[e].alive) continue;
                const auto& fs = m.edgeFaces(e);
                if (fs.size() != 2) continue;
                for (Id v : m.edges[e].v)
                    for (bool front : {true, false}) {
                        Vec2 a = faceTexCoord(m.faces[fs[0]], front, m.pos(v), &mat);
                        Vec2 b = faceTexCoord(m.faces[fs[1]], front, m.pos(v), &mat);
                        worst = std::max(worst, (a - b).length());
                    }
            }
            return worst;
        };
        Mesh m;
        rect(m, -5, -5, 5, 5);
        Id f = onlyFace(m);
        TerrainBrush b;
        b.radius = 2;
        b.force = 1;
        TerrainStroke s(TerrainMode::Raise, b);
        CHECK(s.begin(m, Vec3(0, 0, 0), f, Vec3(0, 0, 1)));
        for (int i = 0; i < 20; ++i) s.apply(m, Vec3(0.1 * i, 0, 0), 0.05);
        s.finish(m, Vec3(2, 0, 0));
        CHECK(maxSeam(m) < 1e-9);

        // Terrain sculpted before axes existed heals on the next stroke.
        for (Face& F : m.faces) F.front.axis = F.back.axis = Vec3();
        CHECK(maxSeam(m) > 1e-3);
        Id hit = kNone;
        for (Id i = 0; i < (Id)m.faces.size(); ++i)
            if (m.faces[i].alive && m.pointInFace(i, Vec3(4.5, 4.5, 0))) hit = i;
        TerrainStroke again(TerrainMode::Lower, b);
        CHECK(again.begin(m, Vec3(4.5, 4.5, 0), hit, Vec3(0, 0, 1)));
        again.apply(m, Vec3(4.5, 4.5, 0), 0.1);
        CHECK(maxSeam(m) < 1e-9);
    });

    test("material brush: paint weights mix and erase", [] {
        Vertex v;
        paintVertex(v, 3, 0.5);
        CHECK(v.paint.size() == 1 && std::fabs(v.paint[0].weight - 0.5f) < 1e-6);
        paintVertex(v, 7, 0.5); // mixes: 3 fades to 0.25, 7 gets 0.5
        float w3 = 0, w7 = 0, sum = 0;
        for (auto& w : v.paint) { sum += w.weight; if (w.material == 3) w3 = w.weight; if (w.material == 7) w7 = w.weight; }
        CHECK(std::fabs(w3 - 0.25f) < 1e-6 && std::fabs(w7 - 0.5f) < 1e-6 && sum <= 1.0f + 1e-6);
        for (int i = 0; i < 40; ++i) paintVertex(v, 7, 0.5);
        CHECK(v.paint.size() == 1 && v.paint[0].material == 7 && v.paint[0].weight > 0.999f);
        for (int i = 0; i < 40; ++i) paintVertex(v, kNone, 0.5);
        CHECK(v.paint.empty());
    });

    test("material brush: masks laid out for drawing find each tile's texels through the index", [] {
        FaceMask mk;
        mk.u = Vec3(1, 0, 0) * 100, mk.v = Vec3(0, 1, 0) * 100;
        mk.mats[0] = 3;
        auto tile = [&](int x, int y, uint8_t v) {
            auto t = std::make_shared<MaskTile>();
            std::fill_n(t->slotWritable(0), kMaskTexels, v);
            t->summarize();
            mk.tiles[{x, y}] = t;
        };
        tile(-1, 0, 50), tile(2, 1, 200);   // (apart: a box of 4 x 2 with gaps)
        MaskAtlas atlas;
        FaceMask other = mk;
        other.tiles.erase({2, 1});
        atlas.add(other);   // (another face first: its run and its cell before)
        const auto regions = atlas.add(mk);
        // (one material: a page of a byte a texel, no colour page)
        CHECK(regions.size() == 1 && atlas.pages.size() == 1 && atlas.pages[0].one && atlas.pages[0].color.empty() && atlas.filled[1] == 3);
        CHECK(atlas.pages[0].cover.size() == size_t(kMaskPageSize) * kMaskPageSize);
        const MaskAtlas::Region& r = regions[0];
        CHECK(r.base == 1 && r.w == 4 && r.h == 2 && r.x0 == -1 && r.y0 == 0 && r.has[0] && !r.has[1] && !r.colour && r.one);
        CHECK(atlas.used == 9 && atlas.indexRows() == 1);
        // a point on the tile (2, 1): its texel from the box's corner, through the index to its cell, on the page
        const Vec3 p((2 * kMaskTile + 10.5) / 100, (kMaskTile + 20.5) / 100, 0);
        float t[2];
        maskCornerTexel(mk, r, p, t);
        const int tx = int(std::floor(t[0] / kMaskTile)), ty = int(std::floor(t[1] / kMaskTile));
        CHECK(tx == 3 && ty == 1);
        const uint8_t* e = atlas.index.data() + size_t(r.base + ty * r.w + tx) * 4;
        CHECK(e[3] == 255);
        const int px = e[0] * kMaskCell + 1 + int(t[0] - tx * kMaskTile), py = e[1] * kMaskCell + 1 + int(t[1] - ty * kMaskTile);
        CHECK(atlas.pages[0].cover[size_t(py) * kMaskPageSize + px] == 200);
        const uint8_t* gap = atlas.index.data() + size_t(r.base + 0 * r.w + 1) * 4;   // (tile (0, 0): none)
        CHECK(gap[3] == 0);

        // a face of two materials and a colour: a page of four (RGBA), and a colour page beside it
        FaceMask two = mk;
        two.mats[1] = 5;
        {
            auto t = std::make_shared<MaskTile>(*two.tiles.at({2, 1}));
            std::fill_n(t->slotWritable(1), kMaskTexels, uint8_t(30));
            std::fill_n(t->colorWritable(), kMaskTileBytes, uint8_t(90));
            t->summarize();
            two.tiles[{2, 1}] = t;
        }
        CHECK(maskOneSlot(mk) == 0 && maskOneSlot(two) == -1);
        const auto r2 = atlas.add(two);
        CHECK(r2.size() == 1 && atlas.pages.size() == 2 && !atlas.pages[1].one && !r2[0].one && r2[0].has[0] && r2[0].has[1] && r2[0].colour);
        CHECK(atlas.pages[1].cover.size() == size_t(kMaskPageSize) * kMaskPageSize * 4 && !atlas.pages[1].color.empty());
        CHECK(atlas.filled[0] == 2 && atlas.filled[1] == 3);   // (the one-slot page goes on being filled by its own kind)
        // its tile (2, 1) on the page: both slots' channels, and the colour
        const uint8_t* e2 = atlas.index.data() + size_t(r2[0].base + 1 * r2[0].w + 3) * 4;
        const size_t at2 = (size_t(e2[1] * kMaskCell + 1 + 20) * kMaskPageSize + size_t(e2[0] * kMaskCell + 1 + 10)) * 4;
        CHECK(e2[3] == 255 && atlas.pages[1].cover[at2] == 200 && atlas.pages[1].cover[at2 + 1] == 30 && atlas.pages[1].color[at2 + 3] == 90);
    });

    test("material brush: a mask as a file keeps it, read back the same; empty tiles and what is past the budget left out", [] {
        FaceMask mk;
        mk.origin = Vec3(0.25, -1, 2);
        mk.u = Vec3(1, 0, 0) * kMaskDensity, mk.v = Vec3(0, 1, 0) * kMaskDensity;
        mk.mats = {2, 7, -1, -1};
        int made = 0;
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 13; ++x) {   // (39 tiles: a picture two rows of 32 deep)
                auto t = std::make_shared<MaskTile>();
                uint8_t* p = t->slotWritable((x + y) % 2);
                for (size_t i = 0; i < kMaskTexels; ++i) p[i] = uint8_t((i * 7 + size_t(x) * 13 + size_t(y)) % 200 + 1);
                if (x == 4) std::fill_n(t->colorWritable(), kMaskTileBytes, uint8_t(x * 11));
                t->summarize();
                mk.tiles[{x - 6, y - 1}] = t;
                ++made;
            }
        int w, h;
        const auto pic = maskPicture(mk, 0, w, h);
        CHECK(maskPictureCount(mk.tiles.size()) == 1 && w == kMaskTile * 32 && h == 2 * kMaskTile * 2 && pic.size() == size_t(w) * h * 4);
        std::vector<MaskTileKey> keys;
        for (const auto& [k, t] : mk.tiles) keys.push_back(k);
        for (int i = 0; i < 30; ++i) keys.push_back({100 + i, 100});   // (more keys than the picture has: it is the wrong size)
        auto bad = maskFromFrame(mk.origin, mk.u, mk.v, {2, 7, -1, -1});
        CHECK(bad && !readMaskPicture(*bad, keys, 0, pic.data(), w, h, size_t(w) * 4) && bad->tiles.empty());
        keys.resize(mk.tiles.size());
        keys[3] = kNoMaskKey;   // (a key the file got wrong: that tile skipped)
        auto back = maskFromFrame(mk.origin, mk.u, mk.v, {2, 7, -1, -1}, 5);
        CHECK(back && back->mats[0] == 2 && back->mats[1] == -1);   // (material 7: past the model's 5)
        CHECK(readMaskPicture(*back, keys, 0, pic.data(), w, h, size_t(w) * 4));
        CHECK(back->tiles.size() == mk.tiles.size() - 1);
        bool same = true;
        for (const auto& [k, t] : back->tiles) {
            const MaskTile& o = *mk.tiles.at(k);
            for (int s = 0; s < kMaskSlots; ++s) same = same && t->planes[s] == o.planes[s];
            same = same && t->color == o.color && t->has == o.has;
        }
        CHECK(same);
        CHECK(!maskFromFrame(Vec3(), Vec3(1e-6, 0, 0), mk.v, {0, -1, -1, -1}) && !maskFromFrame(Vec3(NAN, 0, 0), mk.u, mk.v, {0, -1, -1, -1}));
        // nothing painted: no tiles
        FaceMask none = mk;
        for (auto& [k, t] : none.tiles) t = std::make_shared<MaskTile>();
        const auto blank = maskPicture(none, 0, w, h);
        auto empty = maskFromFrame(mk.origin, mk.u, mk.v, {2, 7, -1, -1});
        keys[3] = std::next(mk.tiles.begin(), 3)->first;
        CHECK(readMaskPicture(*empty, keys, 0, blank.data(), w, h, size_t(w) * 4) && empty->tiles.empty());
        MaskBudget all;
        CHECK(!finishedMask(empty, {}, all) && !all.over);
        // the budget: a mask that does not fit is left out, one that does is kept
        MaskBudget budget;
        budget.left = 20 * kMaskTexels;
        auto whole = std::make_shared<FaceMask>(mk);
        const auto kept = finishedMask(whole, {}, budget);
        CHECK(!kept && budget.over && budget.left == 20 * kMaskTexels);   // (39 tiles: more than 20 tiles' worth)
        auto small = std::make_shared<FaceMask>(mk);
        while (small->tiles.size() > 5) small->tiles.erase(small->tiles.begin());
        CHECK(finishedMask(small, {}, budget) && budget.left == 15 * kMaskTexels);
        (void)made;
    });

    test("material brush: paints a picture over one big face, finer than the face, and adds nothing", [] {
        Mesh m;
        rect(m, 0, 0, 10, 10);
        Id f = onlyFace(m);
        m.faces[f].front.material = m.faces[f].back.material = 1; // the face's own texture
        const size_t nv = m.vertices.size(), ne = m.edges.size(), nf = m.faces.size();
        TerrainBrush b;
        b.radius = 0.05;   // (5 cm: far smaller than the face)
        b.hardness = 0.5;
        TerrainStroke s(TerrainMode::Paint, b);
        s.setPaintMaterial(2);
        const Vec3 c(5, 5, 0);
        CHECK(s.begin(m, c, f, Vec3(0, 0, 1)));
        for (int i = 0; i < 10; ++i) s.apply(m, c, 0.05);
        s.finish(m, c);
        CHECK(m.vertices.size() == nv && m.edges.size() == ne && m.faces.size() == nf);
        for (const Vertex& v : m.vertices) CHECK(v.paint.empty() && v.p.z == 0);
        CHECK(m.faces[f].front.material == 1);
        const auto mask = m.faces[f].mask;
        CHECK(mask != nullptr);
        if (!mask) return;
        CHECK(std::fabs(mask->density() - kMaskDensity) < 1e-9);
        int slot = -1;
        for (int k = 0; k < kMaskSlots; ++k) if (mask->mats[k] == 2) slot = k;
        CHECK(slot >= 0);
        auto coverAt = [&](const FaceMask& mk, const Vec3& p, bool colour = false) -> int {
            const Vec2 t = mk.texel(p);
            const int x = (int)std::floor(t.x), y = (int)std::floor(t.y);
            const MaskTileKey key{(int)std::floor(x / double(kMaskTile)), (int)std::floor(y / double(kMaskTile))};
            auto it = mk.tiles.find(key);
            if (it == mk.tiles.end()) return 0;
            const size_t i = (size_t(y - key.second * kMaskTile) * kMaskTile + size_t(x - key.first * kMaskTile)) * 4;
            return colour ? (it->second->hasColour() ? it->second->color[i + 3] : 0) : it->second->cover(i / 4, slot);
        };
        CHECK(coverAt(*mask, c) > 0.7 * 255);
        CHECK(coverAt(*mask, c + Vec3(0.06, 0, 0)) == 0);   // (6 cm away: outside the brush)
        CHECK(mask->tiles.size() <= 4);                   // (only where it was painted)

        // A copy of the mesh (an undo step) keeps its paint while the face is painted again.
        const Mesh before = m;
        TerrainStroke e(TerrainMode::Paint, b);
        e.setPaintMaterial(kNone);   // (erases)
        CHECK(e.begin(m, c, f, Vec3(0, 0, 1)));
        for (int i = 0; i < 40; ++i) e.apply(m, c, 0.05);
        CHECK(!m.faces[f].mask || coverAt(*m.faces[f].mask, c) < 10);
        CHECK(before.faces[f].mask && coverAt(*before.faces[f].mask, c) > 0.7 * 255);

        // A colour over it; moving the face moves its paint.
        m = before;
        TerrainStroke col(TerrainMode::Paint, b);
        col.setPaintColour(true, 1, 0, 0);
        const Vec3 c2(2, 2, 0);
        CHECK(col.begin(m, c2, f, Vec3(0, 0, 1)));
        for (int i = 0; i < 10; ++i) col.apply(m, c2, 0.05);
        CHECK(coverAt(*m.faces[f].mask, c2, true) > 0.7 * 255);
        const auto moved = movedMask(m.faces[f].mask, Vec3(3, 0, 1));
        CHECK(coverAt(*moved, c2 + Vec3(3, 0, 1), true) > 0.7 * 255 && coverAt(*moved, c + Vec3(3, 0, 1)) > 0.7 * 255);
    });

    test("material brush: a small face takes only the tiles it lies on, a plane per material; paint leaves its shape be", [] {
        Mesh m;
        const Vec3 c[3] = {{0, 0, 0}, {1.2, 0, 0}, {0, 0.8, 0}};
        Id v[3];
        for (int i = 0; i < 3; ++i) v[i] = m.addVertexRaw(c[i]);
        for (int i = 0; i < 3; ++i) m.addEdgeRaw(v[i], v[(i + 1) % 3]);
        const Id f = m.addFaceRaw({v[0], v[1], v[2]}, {}, Vec3(0, 0, 1));
        m.touch();
        TerrainBrush b;
        b.radius = 3;   // (far bigger than the face)
        b.hardness = 1;
        TerrainStroke s(TerrainMode::Paint, b);
        s.setPaintMaterial(2);
        const Vec3 at(0.4, 0.3, 0);
        CHECK(s.begin(m, at, f, Vec3(0, 0, 1)));   // (it gives the triangle its texture axis: a change of its own)
        const uint64_t shape = m.shapeRevision();
        for (int i = 0; i < 5; ++i) s.apply(m, at, 0.05);
        CHECK(m.revision != shape && m.shapeRevision() == shape);   // (painted: its shape is as it was)
        CHECK(!m.localChanges().empty() && m.localChanges().back().masksOnly);
        const auto mask = m.faces[f].mask;
        CHECK(mask != nullptr);
        if (!mask) return;
        // 1.2 x 0.8 m at 128 a metre, and its margin: 3 x 2 tiles at most (its box laid out from a tile's corner)
        CHECK(mask->tiles.size() <= 6);
        for (const auto& [key, t] : mask->tiles) CHECK(t->bytes() == kMaskTexels && !t->hasColour());   // (one material's plane)
        // a vertex moved: its shape changed
        TerrainBrush r;
        r.radius = 3, r.force = 1;
        TerrainStroke up(TerrainMode::Raise, r);
        CHECK(up.begin(m, at, f, Vec3(0, 0, 1)));
        up.apply(m, at, 0.05);
        CHECK(m.shapeRevision() == m.revision && m.shapeRevision() != shape);
    });

    test("material brush: a mask compacted keeps every texel the face shows, on fewer tiles", [] {
        const std::vector<Vec3> tri = {{0.3, 0.2, 0}, {1.5, 0.25, 0}, {0.35, 1.0, 0}};
        FaceMask mk;   // (an older mask: its origin anywhere, tiles all round)
        mk.origin = Vec3(-0.731, -0.413, 0);
        mk.u = Vec3(1, 0, 0) * kMaskDensity, mk.v = Vec3(0, 1, 0) * kMaskDensity;
        mk.mats[1] = 4;
        auto value = [](int x, int y) { return uint8_t((x * 7 + y * 13) % 250 + 1); };
        for (int ty = -1; ty < 5; ++ty)
            for (int tx = -1; tx < 5; ++tx) {
                auto t = std::make_shared<MaskTile>();
                uint8_t* p = t->slotWritable(1);
                for (int y = 0; y < kMaskTile; ++y)
                    for (int x = 0; x < kMaskTile; ++x) p[size_t(y) * kMaskTile + x] = value(tx * kMaskTile + x, ty * kMaskTile + y);
                t->summarize();
                mk.tiles[{tx, ty}] = t;
            }
        const auto small = compactedMask(mk, tri);
        CHECK(small != nullptr);
        if (!small) return;
        std::printf("    tiles %zu -> %zu\n", mk.tiles.size(), small->tiles.size());
        CHECK(small->tiles.size() < mk.tiles.size() / 2);
        auto at = [](const FaceMask& m, const Vec3& p) -> int {
            const Vec2 t = m.texel(p);
            const int x = (int)std::floor(t.x), y = (int)std::floor(t.y);
            const MaskTileKey key{(int)std::floor(x / double(kMaskTile)), (int)std::floor(y / double(kMaskTile))};
            auto it = m.tiles.find(key);
            return it == m.tiles.end() ? -1 : it->second->cover(size_t(y - key.second * kMaskTile) * kMaskTile + size_t(x - key.first * kMaskTile), 1);
        };
        int checked = 0;
        for (double a = 0.01; a < 1; a += 0.07)
            for (double b2 = 0.01; a + b2 < 1; b2 += 0.07) {
                const Vec3 p = tri[0] + (tri[1] - tri[0]) * a + (tri[2] - tri[0]) * b2;
                const int before = at(mk, p), after = at(*small, p);
                CHECK(before > 0 && before == after);
                ++checked;
            }
        CHECK(checked > 50);
        // compacted again: as it is
        const auto again = compactedMask(*small, tri);
        CHECK(again && again->tiles.size() == small->tiles.size() && again->origin.nearlyEquals(small->origin, 1e-9));
        for (const auto& [k, t] : small->tiles) CHECK(again && again->tiles.count(k) && again->tiles.at(k) == t);
    });

    test("terrain: max density limits the triangles", [] {
        auto sculpt = [](double density, int& tris, double& shortest) {
            Mesh m;
            rect(m, 0, 0, 6, 6);
            Id f = onlyFace(m);
            if (m.faces[f].normal.z < 0) m.reverseFace(f);
            TerrainBrush b;
            b.radius = 2;
            b.force = 1;
            b.density = density;
            TerrainStroke s(TerrainMode::Raise, b);
            CHECK(s.begin(m, Vec3(3, 3, 0), f, Vec3(0, 0, 1)));
            for (int i = 0; i < 20; ++i) s.apply(m, Vec3(3, 3, 0), 0.05);
            s.finish(m, Vec3(3, 3, 0));
            tris = 0;
            shortest = 1e300;
            for (Id i = 0; i < (Id)m.faces.size(); ++i) tris += m.faces[i].alive;
            for (Id e = 0; e < (Id)m.edges.size(); ++e)
                if (m.edges[e].alive && m.edges[e].soft) shortest = std::min(shortest, m.edgeLength(e));
        };
        TerrainBrush b;
        b.radius = 2;
        CHECK(std::fabs(b.detail() - 0.25) < 1e-12);
        b.density = 2;
        CHECK(std::fabs(b.detail() - 0.5) < 1e-12);
        b.density = 100; // finer than automatic: the automatic size still applies
        CHECK(std::fabs(b.detail() - 0.25) < 1e-12);
        int autoTris, capTris;
        double autoShort, capShort;
        sculpt(0, autoTris, autoShort);
        sculpt(2, capTris, capShort);
        std::printf("    tris auto=%d cap=%d shortest auto=%g cap=%g\n", autoTris, capTris, autoShort, capShort);
        CHECK(capTris * 2 < autoTris);
        // With the curvature-adaptive splitting (Oct 30) some connecting edges
        // come out shorter than the detail; a set density still keeps the mesh
        // clearly coarser.
        CHECK(capShort > 3 * autoShort && capShort >= 0.15);
        CHECK(autoShort < 0.25);
    });

    test("terrain: walls on the plane stay planar", [] {
        Mesh m;
        rect(m, 0, 0, 4, 4);
        Id f = onlyFace(m);
        m.pushPull(f, 2 * m.faces[f].normal.z); // up
        Id top = kNone;
        for (Id i = 0; i < (Id)m.faces.size(); ++i)
            if (m.faces[i].alive && m.faces[i].normal.z > 0.99) top = i;
        TerrainBrush b;
        b.radius = 1.5;
        b.force = 1;
        TerrainStroke s(TerrainMode::Raise, b);
        CHECK(s.begin(m, Vec3(0.5, 2, 2), top, Vec3(0, 0, 1)));
        for (int i = 0; i < 10; ++i) s.apply(m, Vec3(0.5, 2, 2), 0.05);
        int walls = 0;
        for (Id i = 0; i < (Id)m.faces.size(); ++i) {
            if (!m.faces[i].alive || m.faces[i].outer.size() == 3) continue;
            ++walls;
            Plane P = m.facePlane(i);
            for (Id v : m.faceVertices(i)) CHECK(std::fabs(P.distance(m.pos(v))) < 1e-9);
        }
        CHECK_EQ(walls, 5);
        double top2 = 0;
        for (const Vertex& v : m.vertices) if (v.alive) top2 = std::max(top2, v.p.z);
        CHECK(top2 > 2.3);
    });

    // ---- solid tools ------------------------------------------------------------
    // Axis-aligned box [mn, mx] drawn as loose geometry.
    auto solidBox = [](Mesh& m, Vec3 mn, Vec3 mx) {
        m.drawPolyline({{mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z}}, true);
        Vec3 c((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z);
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.facePlane(f).contains(c) && m.pointInFace(f, c)) {
                m.pushPull(f, (mx.z - mn.z) * m.faces[f].normal.z);
                return;
            }
    };
    auto boxMesh = [&](Vec3 mn, Vec3 mx) {
        Mesh m;
        solidBox(m, mn, mx);
        return m;
    };
    auto cylinder = [](Vec3 c, double r, double h, int n) {
        Mesh m;
        std::vector<Vec3> pts;
        for (int i = 0; i < n; ++i) pts.push_back(c + Vec3(r * std::cos(2 * kPi * i / n), r * std::sin(2 * kPi * i / n), 0));
        m.drawPolyline(pts, true, m.newCurveId());
        Id f = onlyFace(m);
        m.pushPull(f, h * m.faces[f].normal.z);
        return m;
    };
    auto near = [](double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol; };
    // Every face lies in its plane and the result is a closed solid.
    auto wellFormed = [](const Mesh& m) {
        if (!isSolid(m)) return false;
        for (Id e = 0; e < (Id)m.edges.size(); ++e) {
            if (!m.edges[e].alive) continue;
            int n = 0;
            for (Id f : m.edgeFaces(e)) n += m.faces[f].alive;
            if (n != 2) return false;
        }
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive) continue;
            Plane P = m.facePlane(f);
            for (Id v : m.faceVertices(f))
                if (std::fabs(P.distance(m.pos(v))) > 1e-7) return false;
        }
        return true;
    };

    test("solids: closed box is a solid, open box is not", [&] {
        Mesh m = boxMesh(Vec3(0, 0, 0), Vec3(2, 1, 1));
        CHECK(isSolid(m));
        CHECK(near(solidVolume(m), 2));
        Mesh open = m;
        for (Id f = 0; f < (Id)open.faces.size(); ++f)
            if (open.faces[f].alive && open.faces[f].normal.z > 0.9) open.eraseFace(f);
        std::string why;
        CHECK(!isSolid(open, &why));
        CHECK(why.find("one face") != std::string::npos);
        CHECK_EQ(solidVolume(open), 0.0);
        // Reversed faces are fixed up for the operation.
        Mesh rev = m;
        for (Id f = 0; f < (Id)rev.faces.size(); ++f)
            if (rev.faces[f].alive && f % 2) rev.reverseFace(f);
        CHECK(isSolid(rev));
        CHECK(near(solidVolume(rev), 2));
    });

    test("solids: overlapping boxes union / subtract / intersect", [&] {
        Mesh a = boxMesh(Vec3(0, 0, 0), Vec3(1, 1, 1));
        Mesh b = boxMesh(Vec3(0.5, 0.5, 0.5), Vec3(1.5, 1.5, 1.5));
        Mesh u, d, i;
        std::string err;
        CHECK(booleanMeshes(a, b, BoolOp::Union, u, &err));
        CHECK(booleanMeshes(a, b, BoolOp::Difference, d, &err));
        CHECK(booleanMeshes(a, b, BoolOp::Intersect, i, &err));
        CHECK(err.empty());
        CHECK(wellFormed(u) && wellFormed(d) && wellFormed(i));
        CHECK(near(solidVolume(u), 1.875));
        CHECK(near(solidVolume(d), 0.875));
        CHECK(near(solidVolume(i), 0.125));
        CHECK_EQ(i.aliveFaceCount(), 6);
        CHECK_EQ(d.aliveFaceCount(), 9); // three notched faces + three faces of the cut corner + three untouched
        CHECK_EQ(u.aliveFaceCount(), 12);
        // Faces stay n-gons: the notched faces are L-shaped hexagons.
        int hex = 0;
        for (const Face& F : d.faces) hex += F.alive && F.outer.size() == 6;
        CHECK_EQ(hex, 3);
    });

    test("solids: flush faces merge, touching faces vanish", [&] {
        Mesh a = boxMesh(Vec3(0, 0, 0), Vec3(1, 1, 1));
        Mesh b = boxMesh(Vec3(0.5, 0, 0), Vec3(1.5, 1, 1)); // shares four side planes
        Mesh u, d, i;
        CHECK(booleanMeshes(a, b, BoolOp::Union, u));
        CHECK(booleanMeshes(a, b, BoolOp::Difference, d));
        CHECK(booleanMeshes(a, b, BoolOp::Intersect, i));
        CHECK(wellFormed(u) && wellFormed(d) && wellFormed(i));
        CHECK(near(solidVolume(u), 1.5) && near(solidVolume(d), 0.5) && near(solidVolume(i), 0.5));
        CHECK_EQ(u.aliveFaceCount(), 6);
        CHECK_EQ(u.aliveEdgeCount(), 12);
        CHECK_EQ(d.aliveFaceCount(), 6);
        CHECK_EQ(i.aliveFaceCount(), 6);

        Mesh c = boxMesh(Vec3(1, 0, 0), Vec3(2, 1, 1)); // touches a's +x face
        Mesh j;
        CHECK(booleanMeshes(a, c, BoolOp::Union, j));
        CHECK(wellFormed(j) && near(solidVolume(j), 2));
        CHECK_EQ(j.aliveFaceCount(), 6);
        CHECK(booleanMeshes(a, c, BoolOp::Difference, j));
        CHECK(wellFormed(j) && near(solidVolume(j), 1));
        CHECK_EQ(j.aliveFaceCount(), 6);
        CHECK(booleanMeshes(a, c, BoolOp::Intersect, j));
        CHECK_EQ(j.aliveFaceCount(), 0);
    });

    test("solids: drilling a hole makes faces with holes", [&] {
        Mesh plate = boxMesh(Vec3(0, 0, 0), Vec3(2, 2, 1));
        Mesh drill = boxMesh(Vec3(0.5, 0.5, -1), Vec3(1.5, 1.5, 2));
        Mesh r;
        CHECK(booleanMeshes(plate, drill, BoolOp::Difference, r));
        CHECK(wellFormed(r));
        CHECK(near(solidVolume(r), 3));
        CHECK_EQ(r.aliveFaceCount(), 10);
        int holed = 0;
        for (const Face& F : r.faces) holed += F.alive && F.holes.size() == 1;
        CHECK_EQ(holed, 2);
        // A pocket that stops inside the plate.
        Mesh pocket = boxMesh(Vec3(0.5, 0.5, 0.5), Vec3(1.5, 1.5, 2));
        CHECK(booleanMeshes(plate, pocket, BoolOp::Difference, r));
        CHECK(wellFormed(r) && near(solidVolume(r), 3.5));
        CHECK_EQ(r.aliveFaceCount(), 11);
        // A cutter fully inside leaves a void (inward-facing inner shell).
        Mesh inner = boxMesh(Vec3(0.5, 0.5, 0.25), Vec3(1.5, 1.5, 0.75));
        CHECK(booleanMeshes(plate, inner, BoolOp::Difference, r));
        CHECK(isSolid(r) && near(solidVolume(r), 3.5));
        CHECK_EQ(r.aliveFaceCount(), 12);
    });

    test("solids: cylinder through a box keeps soft sides and n-gon caps", [&] {
        Mesh boxm = boxMesh(Vec3(-1, -1, 0), Vec3(1, 1, 1));
        Mesh cyl = cylinder(Vec3(0, 0, -0.5), 0.5, 2, 24);
        CHECK(isSolid(cyl));
        const double prism = 24 * 0.5 * 0.25 * std::sin(2 * kPi / 24); // cross-section area of the 24-gon
        Mesh r;
        CHECK(booleanMeshes(boxm, cyl, BoolOp::Difference, r));
        CHECK(wellFormed(r));
        CHECK(near(solidVolume(r), 4 - prism, 1e-6));
        int soft = 0, ring = 0;
        for (const Edge& E : r.edges) soft += E.alive && E.soft;
        for (const Face& F : r.faces) ring += F.alive && F.holes.size() == 1 && F.holes[0].size() == 24;
        CHECK_EQ(soft, 24);
        CHECK_EQ(ring, 2);
        Mesh i;
        CHECK(booleanMeshes(boxm, cyl, BoolOp::Intersect, i));
        CHECK(wellFormed(i) && near(solidVolume(i), prism, 1e-6));
        // Rotated, off-axis cutter: generic intersection curves.
        Mesh tilted = cyl;
        std::set<Id> all;
        for (Id v = 0; v < (Id)tilted.vertices.size(); ++v)
            if (tilted.vertices[v].alive) all.insert(v);
        tilted.transformVertices(all, Mat4::translation(Vec3(0.3, 0.1, 0.5)) * Mat4::rotation(Vec3(1, 0.3, 0), 0.7) *
                                          Mat4::translation(Vec3(0, 0, -0.5)), false);
        Mesh u;
        CHECK(booleanMeshes(boxm, tilted, BoolOp::Union, u));
        CHECK(booleanMeshes(boxm, tilted, BoolOp::Difference, r));
        CHECK(booleanMeshes(boxm, tilted, BoolOp::Intersect, i));
        CHECK(wellFormed(u) && wellFormed(r) && wellFormed(i));
        double vu = solidVolume(u), vr = solidVolume(r), vi = solidVolume(i);
        CHECK(near(vr + vi, 4, 1e-6));
        CHECK(near(vu, 4 + solidVolume(tilted) - vi, 1e-6));
    });

    test("solids: random and grid-aligned pairs keep volumes consistent", [&] {
        uint32_t seed = 12345;
        auto rnd = [&] { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / double(1 << 24); };
        auto moved = [](Mesh m, const Mat4& xf) {
            std::set<Id> all;
            for (Id v = 0; v < (Id)m.vertices.size(); ++v)
                if (m.vertices[v].alive) all.insert(v);
            m.transformVertices(all, xf, false);
            return m;
        };
        int bad = 0;
        for (int it = 0; it < 200; ++it) {
            Mesh a, b;
            if (it % 2) {
                // Grid-snapped boxes: many coplanar faces and shared edges/vertices.
                auto g = [&] { return std::floor(rnd() * 4) * 0.5; };
                Vec3 p(g(), g(), g());
                a = boxMesh(Vec3(0, 0, 0), Vec3(1.5, 1.5, 1.5));
                b = boxMesh(p, p + Vec3(0.5 + g(), 0.5 + g(), 0.5 + g()));
            } else {
                a = boxMesh(Vec3(0, 0, 0), Vec3(1, 1, 1));
                Mat4 xf = Mat4::translation(Vec3(rnd(), rnd(), rnd())) *
                          Mat4::rotation(Vec3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5), rnd() * 3);
                b = it % 4 == 0 ? moved(cylinder(Vec3(0, 0, -0.5), 0.3 + rnd() * 0.3, 1.2, 12 + it % 7), xf)
                                : moved(boxMesh(Vec3(-0.4, -0.3, -0.35), Vec3(0.4, 0.3, 0.35)), xf);
            }
            Mesh u, d, i;
            std::string err;
            bool ok = booleanMeshes(a, b, BoolOp::Union, u, &err) && booleanMeshes(a, b, BoolOp::Difference, d, &err) &&
                      booleanMeshes(a, b, BoolOp::Intersect, i, &err);
            // Signed volume straight from the faces: also defined for results that
            // touch themselves along an edge (not solids in the strict sense).
            auto vol = [](const Mesh& m) {
                double v = 0;
                for (Id f = 0; f < (Id)m.faces.size(); ++f) {
                    if (!m.faces[f].alive) continue;
                    Vec3 bu, bv;
                    planeBasis(m.faces[f].normal, bu, bv);
                    std::vector<std::vector<Vec2>> loops;
                    std::vector<Vec3> flat;
                    std::vector<std::vector<Id>> ls = {m.faces[f].outer};
                    for (const auto& h : m.faces[f].holes) ls.push_back(h);
                    for (const auto& L : ls) {
                        loops.emplace_back();
                        for (Id x : L) {
                            loops.back().emplace_back(m.pos(x).dot(bu), m.pos(x).dot(bv));
                            flat.push_back(m.pos(x));
                        }
                    }
                    for (const auto& t : triangulatePolygon(loops)) v += flat[t[0]].dot(flat[t[1]].cross(flat[t[2]])) / 6;
                }
                return v;
            };
            double va = vol(a), vb = vol(b), vu = vol(u), vd = vol(d), vi = vol(i);
            bool good = ok && near(vd + vi, va, 1e-6) && near(vu, va + vb - vi, 1e-6);
            // Results may touch themselves along an edge (grid cases); only check
            // closedness when the pieces are regular solids.
            for (const Mesh* r : {&u, &d, &i}) {
                if (r->aliveFaceCount() == 0) continue;
                std::string why;
                if (!isSolid(*r, &why) && why.find("more than two") == std::string::npos) good = false;
            }
            if (!good) {
                ++bad;
                std::printf("    case %d: ok=%d err='%s' va=%g vb=%g vu=%g vd=%g vi=%g\n", it, ok, err.c_str(), va, vb, vu, vd, vi);
            }
        }
        CHECK_EQ(bad, 0);
    });

    test("solids: split gives three pieces that add up", [&] {
        Mesh a = boxMesh(Vec3(0, 0, 0), Vec3(1, 1, 1));
        Mesh b = boxMesh(Vec3(0.25, 0.25, 0.5), Vec3(2, 2, 2));
        Mesh x, y, z;
        CHECK(splitMeshes(a, b, x, y, z));
        CHECK(wellFormed(x) && wellFormed(y) && wellFormed(z));
        double va = solidVolume(a), vb = solidVolume(b);
        CHECK(near(solidVolume(x) + solidVolume(y), va));
        CHECK(near(solidVolume(z) + solidVolume(y), vb));
        CHECK(near(solidVolume(y), 0.75 * 0.75 * 0.5));
    });

    test("solids: not a solid gives a message and no result", [&] {
        Mesh a = boxMesh(Vec3(0, 0, 0), Vec3(1, 1, 1));
        Mesh b;
        rect(b, 0, 0, 1, 1, 0.5);
        Mesh r;
        std::string err;
        CHECK(!booleanMeshes(a, b, BoolOp::Union, r, &err));
        CHECK(err.find("second solid is not a solid") != std::string::npos);
        CHECK_EQ(r.aliveFaceCount(), 0);
    });

    test("solids: component subtract, trim and split", [&] {
        auto twoBoxes = [&](Document& d, Id& target, Id& cutter) {
            solidBox(d.mesh(), Vec3(0, 0, 0), Vec3(2, 2, 1));
            target = makeComponent(d.state, selectAllGeometry(d), "Plate");
            solidBox(d.mesh(), Vec3(0.5, 0.5, -1), Vec3(1.5, 1.5, 2));
            cutter = makeComponent(d.state, selectAllGeometry(d), "Peg");
        };
        auto defVolume = [](const Document& d, Id inst) {
            return solidVolume(d.state.defs[d.state.instances[inst].def].mesh);
        };
        {
            Document d;
            Id plate, peg;
            twoBoxes(d, plate, peg);
            CHECK(instanceIsSolid(d.state, plate) && instanceIsSolid(d.state, peg));
            Selection out;
            std::string err;
            CHECK(solidOperation(d.state, SolidOp::Subtract, peg, plate, &out, &err));
            CHECK(!d.state.instances[peg].alive && d.state.instances[plate].alive);
            CHECK(out.instances == std::set<Id>{plate});
            CHECK(near(defVolume(d, plate), 3));
            // The result keeps the instance's own axes.
            CHECK(d.state.instances[plate].xf.isIdentity());
        }
        {
            Document d;
            Id plate, peg;
            twoBoxes(d, plate, peg);
            // Move the plate's instance: the result must stay where it is in the world.
            d.state.instances[plate].xf = Mat4::translation(Vec3(0.25, 0, 0)) * d.state.instances[plate].xf;
            Id copy = cloneInstance(d.state, plate);
            d.state.instances[copy].xf = Mat4::translation(Vec3(10, 0, 0)) * d.state.instances[copy].xf;
            CHECK(solidOperation(d.state, SolidOp::Trim, peg, plate));
            CHECK(d.state.instances[peg].alive && near(defVolume(d, peg), 3));
            CHECK(near(defVolume(d, plate), 3));
            CHECK(near(defVolume(d, copy), 4)); // the other copy keeps the old definition
            CHECK(d.state.instances[plate].def != d.state.instances[copy].def);
            Vec3 mn, mx;
            CHECK(instanceBounds(d.state, plate, mn, mx));
            CHECK(mn.nearlyEquals(Vec3(0.25, 0, 0)) && mx.nearlyEquals(Vec3(2.25, 2, 1)));
        }
        {
            Document d;
            Id plate, peg;
            twoBoxes(d, plate, peg);
            Selection out;
            CHECK(solidOperation(d.state, SolidOp::Split, peg, plate, &out));
            CHECK_EQ((int)out.instances.size(), 3);
            double total = 0;
            for (Id i : out.instances) total += defVolume(d, i);
            CHECK(near(total, 4 + 3 - 1));
            CHECK(near(defVolume(d, peg), 2) && near(defVolume(d, plate), 3));
            CHECK(d.state.defs[d.state.instances[peg].def].name == "Peg");
            CHECK(d.state.defs[d.state.instances[plate].def].name == "Plate");
        }
        {
            Document d;
            Id plate, peg;
            twoBoxes(d, plate, peg);
            CHECK(solidOperation(d.state, SolidOp::Union, peg, plate));
            CHECK(!d.state.instances[peg].alive && near(defVolume(d, plate), 6));
            Id far = kNone;
            solidBox(d.mesh(), Vec3(5, 5, 5), Vec3(6, 6, 6));
            far = makeComponent(d.state, selectAllGeometry(d), "Far");
            std::string err;
            ModelState before = d.state;
            CHECK(!solidOperation(d.state, SolidOp::Intersect, far, plate, nullptr, &err));
            CHECK(!err.empty() && d.state.instances[far].alive && d.state.instances[plate].alive);
        }
    });

    test("knife: a flat face splits solids, open surfaces and only what it covers", [&] {
        auto square = [](Mesh& k, double half, double z, double cx = 0, double cy = 0) {
            k.drawPolyline({Vec3(cx - half, cy - half, z), Vec3(cx + half, cy - half, z), Vec3(cx + half, cy + half, z),
                            Vec3(cx - half, cy + half, z)}, true);
        };
        std::string err;
        std::vector<Mesh> pieces;
        // A solid box cut across: two solids, closed at the cut.
        {
            Mesh box, knife;
            solidBox(box, Vec3(0, 0, 0), Vec3(1, 1, 1));
            square(knife, 3, 0.4, 0.5, 0.5);
            CHECK(knifeMesh(box, knife, pieces, &err));
            CHECK_EQ((int)pieces.size(), 2);
            double v = 0;
            for (const Mesh& p : pieces) {
                CHECK(isSolid(p));
                CHECK_EQ(p.aliveFaceCount(), 6);
                v += solidVolume(p);
            }
            CHECK(near(v, 1) && (near(solidVolume(pieces[0]), 0.4) || near(solidVolume(pieces[0]), 0.6)));
        }
        // A sphere and a torus (the cut is a ring with a hole): volumes add up.
        for (PrimitiveKind kind : {PrimitiveKind::Sphere, PrimitiveKind::Torus}) {
            PrimitiveParams pp;
            pp.kind = kind;
            pp.radius = 1;
            pp.radius2 = 0.4;
            Mesh b, knife;
            CHECK(buildPrimitive(pp, b));
            Vec3 mn, mx;
            bool any;
            b.bounds(mn, mx, any);
            square(knife, 5, (mn.z + mx.z) / 2 + 0.123);
            CHECK(knifeMesh(b, knife, pieces, &err));
            CHECK_EQ((int)pieces.size(), 2);
            double v = 0;
            for (const Mesh& p : pieces) {
                CHECK(isSolid(p));
                v += solidVolume(p);
            }
            CHECK(std::fabs(v - solidVolume(b)) < 1e-9);
        }
        // An open box (no lid) is not a solid: cut into two open parts, no caps.
        {
            Mesh o, knife;
            solidBox(o, Vec3(0, 0, 0), Vec3(1, 1, 1));
            for (Id f = 0; f < (Id)o.faces.size(); ++f)
                if (o.faces[f].alive && o.faces[f].normal.z > 0.9) o.eraseFace(f);
            square(knife, 2, 0.5, 0.5, 0.5);
            CHECK(knifeMesh(o, knife, pieces, &err));
            CHECK_EQ((int)pieces.size(), 2);
            std::multiset<int> counts;
            for (const Mesh& p : pieces) counts.insert(p.aliveFaceCount());
            CHECK(counts == std::multiset<int>({4, 5}));
        }
        // Two boxes, the knife only through one of them: that one splits, the
        // other stays whole, in the component.
        {
            Mesh two, knife;
            solidBox(two, Vec3(0, 0, 0), Vec3(1, 1, 1));
            solidBox(two, Vec3(3, 0, 0), Vec3(4, 1, 1));
            square(knife, 1, 0.5, 0.5, 0.5);
            CHECK(knifeMesh(two, knife, pieces, &err));
            // Two parts: the cut-off half; the other half keeps the untouched box.
            CHECK_EQ((int)pieces.size(), 2);
            CHECK(near(solidVolume(pieces[0]) + solidVolume(pieces[1]), 2));
            CHECK(near(std::max(solidVolume(pieces[0]), solidVolume(pieces[1])), 1.5));
            double v = 0;
            for (const Mesh& p : pieces) {
                CHECK(isSolid(p));
                v += solidVolume(p);
            }
            CHECK(near(v, 2));
        }
        // Warped quads (as sculpted or imported surfaces have) are cut too.
        {
            Mesh w, knife;
            const int n = 8;
            std::vector<std::vector<Id>> v(n + 1, std::vector<Id>(n + 1));
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= n; ++j)
                    v[i][j] = w.addVertexRaw(Vec3(i * 0.1, j * 0.1, 0.004 * std::sin(i * 1.7 + j * 2.3)));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) w.addFaceRaw({v[i][j], v[i + 1][j], v[i + 1][j + 1], v[i][j + 1]}, {}, Vec3(0, 0, 1));
            double a0 = 0;
            for (Id f = 0; f < (Id)w.faces.size(); ++f) a0 += w.faceArea(f);
            knife.drawPolyline({Vec3(0.43, -1, -1), Vec3(0.43, 2, -1), Vec3(0.43, 2, 1), Vec3(0.43, -1, 1)}, true);
            CHECK(knifeMesh(w, knife, pieces, &err));
            CHECK_EQ((int)pieces.size(), 2);
            double a1 = 0;
            int faces = 0;
            for (const Mesh& p : pieces)
                for (Id f = 0; f < (Id)p.faces.size(); ++f)
                    if (p.faces[f].alive) a1 += p.faceArea(f), ++faces;
            CHECK_EQ(faces, n * n + n); // the column of quads the knife crosses splits in two
            CHECK(std::fabs(a1 - a0) < 1e-4);
        }
        // Refused: too small to go through, not touching, not flat.
        {
            Mesh box, small, away, bent;
            solidBox(box, Vec3(0, 0, 0), Vec3(1, 1, 1));
            square(small, 0.3, 0.5, 0.5, 0.5);
            CHECK(!knifeMesh(box, small, pieces, &err) && err.find("all the way") != std::string::npos && pieces.empty());
            square(away, 1, 5);
            CHECK(!knifeMesh(box, away, pieces, &err));
            solidBox(bent, Vec3(0, 0, 0), Vec3(1, 1, 1));
            CHECK(!knifeMesh(box, bent, pieces, &err) && err.find("flat") != std::string::npos);
        }
        // As a solid tool on components: the knife a loose face in the model.
        {
            Document d;
            solidBox(d.mesh(), Vec3(0, 0, 0), Vec3(2, 1, 1));
            const Id target = makeComponent(d.state, selectAllGeometry(d), "Bar");
            square(d.mesh(), 2, 0.5, 1, 0.5);
            Id face = kNone;
            for (Id f = 0; f < (Id)d.mesh().faces.size(); ++f)
                if (d.mesh().faces[f].alive) face = f;
            Selection out;
            CHECK(knifeOperation(d.state, kNone, face, target, &out, &err));
            CHECK_EQ((int)out.instances.size(), 2);
            double v = 0;
            for (Id i : out.instances) {
                CHECK(instanceIsSolid(d.state, i));
                v += solidVolume(d.state.defs[d.state.instances[i].def].mesh);
            }
            CHECK(near(v, 2));
            CHECK(d.mesh().faces[face].alive); // the knife stays
        }
    });

    // ---- effects -------------------------------------------------------------
    auto allFaces = [](const Mesh& m) {
        std::set<Id> out;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) out.insert(f);
        return out;
    };
    auto cube = [&](Mesh& m, double a = 1) { solidBox(m, Vec3(0, 0, 0), Vec3(a, a, a)); };
    auto triangleMeshOnly = [](const Mesh& m) {
        for (const Face& F : m.faces)
            if (F.alive && (F.outer.size() != 3 || !F.holes.empty())) return false;
        return true;
    };
    auto worstWarp = [](const Mesh& m) {
        double worst = 0;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive) continue;
            Plane P = m.facePlane(f);
            for (Id v : m.faceVertices(f)) worst = std::max(worst, std::fabs(P.distance(m.pos(v))));
        }
        return worst;
    };
    // A plain upward 10 x 10 grid plane, as one n-gon.
    auto plate = [](Mesh& m, double size = 10) {
        m.groundFacesDown = false;
        m.viewHint = Vec3(0, 0, 10);
        rect(m, 0, 0, size, size);
    };

    test("effects: subdivide reaches the density and stays closed", [&] {
        Mesh m;
        cube(m);
        EffectResult r;
        CHECK(effectSubdivide(m, allFaces(m), 4, &r));
        CHECK(isSolid(m));
        CHECK(near(solidVolume(m), 1.0));
        CHECK(triangleMeshOnly(m));
        CHECK(m.aliveFaceCount() >= 6 * 16);
        CHECK_EQ((int)r.faces.size(), m.aliveFaceCount());
        for (Id e = 0; e < (Id)m.edges.size(); ++e)
            if (m.edges[e].alive) CHECK(m.edgeLength(e) <= 0.25 + 1e-9);
    });
    test("effects: triangulate and merge flat are inverses on a cube", [&] {
        Mesh m;
        cube(m);
        CHECK(effectTriangulate(m, allFaces(m)));
        CHECK_EQ(m.aliveFaceCount(), 12);
        CHECK(isSolid(m));
        CHECK(effectMergeFlat(m, allFaces(m)));
        CHECK_EQ(m.aliveFaceCount(), 6);
        CHECK_EQ(m.aliveVertexCount(), 8);
        CHECK(isSolid(m) && near(solidVolume(m), 1.0));
    });
    test("effects: merge flat keeps a hole and drops collinear vertices", [&] {
        Mesh m;
        plate(m, 10);
        rect(m, 4, 4, 6, 6);
        // Remove the inner square: a plate with a hole.
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].holes.empty()) m.eraseFace(f);
        CHECK_EQ(m.aliveFaceCount(), 1);
        const double area = totalArea(m);
        CHECK(effectSubdivide(m, allFaces(m), 1));
        CHECK(m.aliveFaceCount() > 50);
        CHECK(effectMergeFlat(m, allFaces(m)));
        CHECK_EQ(m.aliveFaceCount(), 1);
        CHECK_EQ(m.faces[onlyFace(m)].holes.size(), size_t(1));
        CHECK_EQ(m.aliveVertexCount(), 8);
        CHECK(near(totalArea(m), area));
    });
    test("effects: noise moves only allowed axes, within the distance", [&] {
        Mesh m;
        cube(m);
        NoiseParams p;
        p.x = p.y = false;
        p.z = true;
        p.amount = 0.2;
        p.scale = 0.4;
        std::vector<Vec2> before;
        CHECK(effectNoise(m, allFaces(m), p));
        CHECK(isSolid(m));
        double moved = 0;
        for (const Vertex& v : m.vertices) {
            if (!v.alive) continue;
            CHECK(v.p.x >= -1e-9 && v.p.x <= 1 + 1e-9 && v.p.y >= -1e-9 && v.p.y <= 1 + 1e-9);
            CHECK(v.p.z >= -0.2 - 1e-9 && v.p.z <= 1.2 + 1e-9);
            double dz = std::min(std::fabs(v.p.z), std::fabs(v.p.z - 1));
            if (v.p.x > 1e-9 && v.p.x < 1 - 1e-9 && v.p.y > 1e-9 && v.p.y < 1 - 1e-9) moved = std::max(moved, dz);
        }
        CHECK(moved > 0.02);
        CHECK(worstWarp(m) < 1e-6);

        Mesh a, b, c;
        cube(a); cube(b); cube(c);
        p.x = p.y = p.z = true;
        p.seed = 7;
        CHECK(effectNoise(a, allFaces(a), p));
        CHECK(effectNoise(b, allFaces(b), p));
        p.seed = 8;
        CHECK(effectNoise(c, allFaces(c), p));
        bool same = a.vertices.size() == b.vertices.size(), differs = false;
        for (size_t i = 0; same && i < a.vertices.size(); ++i) same = a.vertices[i].p.nearlyEquals(b.vertices[i].p, 1e-12);
        for (size_t i = 0; i < std::min(a.vertices.size(), c.vertices.size()); ++i) differs = differs || !a.vertices[i].p.nearlyEquals(c.vertices[i].p, 1e-6);
        CHECK(same && differs);

        p.x = p.y = p.z = false;
        std::string err;
        Mesh d;
        cube(d);
        CHECK(!effectNoise(d, allFaces(d), p, nullptr, &err) && !err.empty());
        CHECK_EQ(d.aliveFaceCount(), 6);
    });
    test("effects: a partial selection leaves its neighbours alone", [&] {
        Mesh m;
        cube(m);
        Id top = kNone;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].normal.z > 0.9) top = f;
        NoiseParams p;
        p.x = p.y = false; // keeps the top's inside within the outline, for the check below
        p.amount = 0.2;
        p.scale = 0.3;
        CHECK(effectNoise(m, {top}, p));
        CHECK(isSolid(m)); // still watertight: the sides took in the new outline vertices
        int planar = 0;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive) continue;
            if (m.faces[f].outer.size() > 3) ++planar;
            Plane P = m.facePlane(f);
            for (Id v : m.faceVertices(f)) CHECK(std::fabs(P.distance(m.pos(v))) < 1e-6);
        }
        CHECK(planar >= 5); // the other faces are still n-gons
        // The top's outline did not move.
        Vec3 mn, mx;
        bool any;
        m.bounds(mn, mx, any);
        for (Id v = 0; v < (Id)m.vertices.size(); ++v) {
            if (!m.vertices[v].alive) continue;
            const Vec3& q = m.pos(v);
            const bool onOutline = q.x < 1e-9 || q.x > 1 - 1e-9 || q.y < 1e-9 || q.y > 1 - 1e-9;
            if (onOutline && q.z > 0.5) CHECK(near(q.z, 1.0));
        }
    });
    test("effects: blur softens a cube without shrinking it away", [&] {
        Mesh m;
        cube(m);
        BlurParams p;
        p.radius = 0.15;
        CHECK(effectBlur(m, allFaces(m), p));
        CHECK(isSolid(m));
        const double v = solidVolume(m);
        CHECK(v > 0.75 && v < 1.05);
        // The sharp corner (1,1,1) is gone, the middle of a face barely moved.
        double farthest = 0;
        for (const Vertex& q : m.vertices)
            if (q.alive) farthest = std::max(farthest, (q.p - Vec3(0.5, 0.5, 0.5)).length());
        CHECK(farthest < 0.82); // a corner is 0.866 away
        Vec3 mn, mx;
        bool any;
        m.bounds(mn, mx, any);
        CHECK(mx.z - mn.z > 0.85);
        // All soft: no creases left.
        for (Id e = 0; e < (Id)m.edges.size(); ++e)
            if (m.edges[e].alive) CHECK(m.edges[e].soft);
    });
    test("effects: blur keeps the outline of a selection", [&] {
        Mesh m;
        cube(m);
        Id top = kNone;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].normal.z > 0.9) top = f;
        CHECK(effectBlur(m, {top}, BlurParams{}));
        CHECK(isSolid(m) && near(solidVolume(m), 1.0));
    });
    test("effects: decimate reaches its targets and keeps the shape", [&] {
        Mesh m;
        cube(m);
        CHECK(effectSubdivide(m, allFaces(m), 8));
        const int fine = m.aliveFaceCount();
        CHECK(fine > 500);
        DecimateParams p;
        p.mergeFlat = false;
        p.ratio = 0.25;
        CHECK(effectDecimate(m, allFaces(m), p));
        CHECK(m.aliveFaceCount() <= fine / 4 + 1);
        CHECK(isSolid(m) && near(solidVolume(m), 1.0));
        // Flat faces collapse first, at no error: at 12 triangles a cube is still
        // exact, and merging brings back its 6 quads.
        p.mergeFlat = true;
        p.ratio = 12.0 / m.aliveFaceCount();
        CHECK(effectDecimate(m, allFaces(m), p));
        CHECK(isSolid(m) && near(solidVolume(m), 1.0));
        CHECK_EQ(m.aliveFaceCount(), 6);
    });
    test("effects: decimate by density on a bumpy plate", [&] {
        Mesh m;
        plate(m);
        NoiseParams n;
        n.x = n.y = false;
        n.amount = 0.4;
        n.scale = 2;
        n.octaves = 1;
        n.detail = 0.25;
        CHECK(effectNoise(m, allFaces(m), n));
        const int fine = m.aliveFaceCount();
        Vec3 mn0, mx0;
        bool any;
        m.bounds(mn0, mx0, any);
        DecimateParams p;
        p.mode = DecimateParams::Density;
        p.density = 2;
        p.mergeFlat = false;
        const int wanted = (int)std::ceil(totalArea(m) * p.density);
        CHECK(effectDecimate(m, allFaces(m), p));
        CHECK(fine > 1000);
        CHECK(m.aliveFaceCount() <= wanted + 1);
        CHECK(m.aliveFaceCount() > 50);
        // The outline keeps its rectangle.
        Vec3 mn, mx;
        m.bounds(mn, mx, any);
        CHECK(near(mn.x, 0) && near(mn.y, 0) && near(mx.x, 10) && near(mx.y, 10));
        CHECK(near(mx.z, mx0.z, 0.15));
    });
    test("effects: decimate leaves neighbours connected", [&] {
        Mesh m;
        cube(m);
        std::set<Id> sides;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && std::fabs(m.faces[f].normal.z) < 0.5) sides.insert(f);
        CHECK(effectSubdivide(m, sides, 8));
        DecimateParams p;
        p.ratio = 0.1;
        std::set<Id> newSides;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && std::fabs(m.faces[f].normal.z) < 0.5) newSides.insert(f);
        CHECK(effectDecimate(m, newSides, p));
        CHECK(isSolid(m) && near(solidVolume(m), 1.0));
    });
    auto cellCounts = [](const Mesh& m) {
        std::map<int, int> c;
        for (const Face& F : m.faces)
            if (F.alive) ++c[(int)F.outer.size()];
        return c;
    };
    test("effects: remesh a plate into a real pattern", [&] {
        for (auto shape : {RemeshParams::Quads, RemeshParams::Hexagons, RemeshParams::Triangles}) {
            Mesh m;
            plate(m);
            RemeshParams p;
            p.shape = shape;
            p.cellsPerMeter = 2;
            EffectResult r;
            CHECK(effectRemesh(m, allFaces(m), p, &r));
            CHECK(worstWarp(m) < 1e-6);
            CHECK(near(totalArea(m), 100.0, 1e-6));
            const int want = shape == RemeshParams::Quads ? 4 : shape == RemeshParams::Hexagons ? 6 : 3;
            auto c = cellCounts(m);
            // Cell area: 0.25 m2 for quads, 0.2165 hexagons, 0.108 triangles.
            const double area = shape == RemeshParams::Quads ? 0.25 : shape == RemeshParams::Hexagons ? 0.2165 : 0.10825;
            const int expected = int(100 / area);
            CHECK(m.aliveFaceCount() > expected * 0.85 && m.aliveFaceCount() < expected * 1.15);
            // Nearly all whole cells have the right number of sides; the rest are at the outline.
            CHECK(c[want] > expected * 0.75);
            // Interior cells are regular: the right size.
            int exact = 0;
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && (int)m.faces[f].outer.size() == want && near(m.faceArea(f), area, 1e-3)) ++exact;
            CHECK(exact > expected * 0.7);
            for (Id f : r.faces) CHECK(f >= 0 && m.faces[f].alive);
        }
    });
    test("effects: remesh a cube stays closed", [&] {
        for (auto shape : {RemeshParams::Quads, RemeshParams::Hexagons, RemeshParams::Triangles}) {
            Mesh m;
            cube(m);
            RemeshParams p;
            p.shape = shape;
            p.cellsPerMeter = 3;
            CHECK(effectRemesh(m, allFaces(m), p));
            std::string why;
            CHECK(isSolid(m, &why));
            CHECK(near(solidVolume(m), 1.0, 1e-6));
            CHECK(worstWarp(m) < 1e-6);
            CHECK(m.aliveFaceCount() > 30);
        }
    });
    test("effects: remesh a curved surface and a partial selection", [&] {
        Mesh m;
        plate(m);
        NoiseParams n;
        n.x = n.y = false;
        n.amount = 0.5;
        n.scale = 4;
        n.octaves = 1;
        CHECK(effectNoise(m, allFaces(m), n));
        RemeshParams p;
        p.shape = RemeshParams::Hexagons;
        p.cellsPerMeter = 1;
        CHECK(effectRemesh(m, allFaces(m), p));
        CHECK(cellCounts(m)[6] > 50);
        CHECK(worstWarp(m) < 0.25); // gently warped, not torn

        Mesh c;
        cube(c);
        Id top = kNone;
        for (Id f = 0; f < (Id)c.faces.size(); ++f)
            if (c.faces[f].alive && c.faces[f].normal.z > 0.9) top = f;
        p.cellsPerMeter = 5;
        CHECK(effectRemesh(c, {top}, p));
        CHECK(isSolid(c));
        CHECK(near(solidVolume(c), 1.0, 1e-6));
        CHECK(worstWarp(c) < 1e-6);
    });
    test("effects: materials and painted weights carry over", [&] {
        Mesh m;
        plate(m, 2);
        Id f = onlyFace(m);
        m.faces[f].front.material = 3;
        m.faces[f].back.material = 5;
        for (Vertex& v : m.vertices)
            if (v.alive) v.paint = {{4, 0.5f}};
        CHECK(effectSubdivide(m, allFaces(m), 2));
        for (const Face& F : m.faces)
            if (F.alive) CHECK(F.front.material == 3 && F.back.material == 5 && F.front.axis.length2() > 0.5);
        for (const Vertex& v : m.vertices)
            if (v.alive) CHECK(v.paint.size() == 1 && v.paint[0].material == 4 && near(v.paint[0].weight, 0.5));
    });
    test("effects: an absurd density is limited, not hung", [&] {
        Mesh m;
        plate(m, 1000);
        EffectResult r;
        CHECK(effectSubdivide(m, allFaces(m), 1000, &r));
        CHECK(r.limited);
        CHECK(m.aliveFaceCount() <= kEffectTriangleLimit + 1000);
    });
    test("effects: components get their own copy, in world coordinates", [&] {
        Document d;
        cube(d.mesh());
        Selection all;
        all.faces = allFaces(d.mesh());
        Id a = makeComponent(d.state, all, "Box");
        Id b = cloneInstance(d.state, a);
        d.state.instances[b].xf = Mat4::translation(Vec3(5, 0, 0));
        d.state.instances[a].xf = Mat4::translation(Vec3(0, 0, 3));
        const Id oldDef = d.state.instances[b].def;
        const int defFaces = d.state.defs[oldDef].mesh.aliveFaceCount();
        Selection sel;
        sel.instances.insert(a);
        CHECK_EQ(effectFaceCount(d.state, sel), 6);
        bool limited = false;
        std::string err;
        NoiseParams p;
        p.x = p.y = false;
        p.amount = 0.1;
        CHECK(applyEffect(d.state, sel, [&](Mesh& m, const std::set<Id>& f, EffectResult* r, std::string* e) {
            return effectNoise(m, f, p, r, e);
        }, &limited, &err));
        CHECK(d.state.instances[a].def != oldDef);
        CHECK_EQ(d.state.instances[b].def, oldDef);
        CHECK_EQ(d.state.defs[oldDef].mesh.aliveFaceCount(), defFaces);
        CHECK(d.state.defs[d.state.instances[a].def].mesh.aliveFaceCount() > defFaces);
        CHECK(d.state.editing == kNone);
        Vec3 mn, mx;
        CHECK(instanceBounds(d.state, a, mn, mx));
        CHECK(near(mn.x, 0, 1e-6) && near(mn.z, 3, 0.11) && near(mx.z, 4, 0.11));
    });

    // ---- walking --------------------------------------------------------------
    // A floor, as a large face facing up.
    auto floorMesh = [](Mesh& m, double s = 30) {
        m.groundFacesDown = false;
        m.viewHint = Vec3(0, 0, 10);
        rect(m, -s, -s, s, s, 0.5);
    };
    auto walkFor = [](Walker& w, double seconds, double fwd, double strafe = 0, bool jump = false, bool run = false) {
        WalkInput in;
        in.forward = fwd;
        in.strafe = strafe;
        in.jump = jump;
        in.run = run;
        w.advance(seconds, in);
    };
    auto worldOf = [](const Mesh& m, CollisionWorld& world) {
        ModelState st;
        st.mesh = m;
        world.buildFromModel(st);
    };
    test("walker: capsule is 1.80 m by 0.30 m and lands on a floor", [&] {
        WalkerParams defaults;
        CHECK(near(defaults.height, 1.80) && near(defaults.radius * 2, 0.30));
        Mesh m;
        floorMesh(m);
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 3));
        CHECK(!w.grounded());
        walkFor(w, 2, 0);
        CHECK(w.grounded());
        CHECK(near(w.feet().z, 0.5, 0.01));
        CHECK(near(w.eye().z - w.feet().z, defaults.eyeHeight, 1e-2));
        CHECK(w.overlaps(Vec3(0, 0, 0.0)));
        CHECK(!w.overlaps(w.feet() + Vec3(0, 0, 0.01)));
    });
    test("walker: W moves where it looks, A/D sideways, at walking speed", [&] {
        Mesh m;
        floorMesh(m);
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 0.5));
        w.setYaw(0);
        walkFor(w, 0.5, 0);
        Vec3 s = w.feet();
        walkFor(w, 2, 1);
        Vec3 d = w.feet() - s;
        CHECK(d.x > 5 && d.x < 6.1 && std::fabs(d.y) < 1e-6 && near(d.z, 0, 0.01));
        walkFor(w, 0.5, 0);
        s = w.feet();
        walkFor(w, 1, 0, 1); // D: to the right of +X is -Y
        d = w.feet() - s;
        CHECK(d.y < -2 && std::fabs(d.x) < 1e-6);
        w.look(kPi / 2, 0); // now looking along +Y
        walkFor(w, 0.5, 0);
        s = w.feet();
        walkFor(w, 1, 1);
        d = w.feet() - s;
        CHECK(d.y > 2 && std::fabs(d.x) < 1e-6);
        walkFor(w, 0.5, 0);
        s = w.feet();
        walkFor(w, 1, 1, 0, false, true);
        CHECK((w.feet() - s).length() > 4.5);
    });
    test("walker: a wall stops it at its radius, also a thin one-sided plane", [&] {
        Mesh m;
        floorMesh(m);
        m.drawPolyline({{3, -10, 0.5}, {3, 10, 0.5}, {3, 10, 4}, {3, -10, 4}}, true);
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 0.5));
        walkFor(w, 3, 1, 0, false, true);
        CHECK(w.feet().x < 3 - 0.149 && w.feet().x > 2.8);
        // Sliding along the wall.
        const double y0 = w.feet().y;
        w.look(0.5, 0);
        walkFor(w, 1, 1);
        CHECK(w.feet().y > y0 + 0.5);
        CHECK(w.feet().x < 3);
        // From the other side as well.
        Walker other(world);
        other.spawn(Vec3(6, 0, 0.5));
        other.setYaw(kPi);
        walkFor(other, 3, 1, 0, false, true);
        CHECK(other.feet().x > 3 + 0.149);
    });
    test("walker: fast falls do not pass through a thin floor", [&] {
        Mesh m;
        floorMesh(m);
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 200));
        walkFor(w, 8, 0);
        CHECK(near(w.feet().z, 0.5, 0.01));
        CHECK(w.grounded());
    });
    test("walker: climbs steps but not walls, jumps up a little more", [&] {
        Mesh m;
        floorMesh(m);
        // Stairs of 0.2 m along +X, starting at x = 2.
        double z = 0.5;
        for (int i = 0; i < 5; ++i) {
            solidBox(m, Vec3(2 + i * 0.3, -3, z), Vec3(2.0 + 1.5, 3, z + 0.2));
            z += 0.2;
        }
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 0.5));
        walkFor(w, 1.15, 1); // five steps up, at the top of the stairs
        CHECK(w.feet().z > 0.5 + 0.9);
        CHECK(w.grounded());

        Mesh tall;
        floorMesh(tall);
        solidBox(tall, Vec3(2, -3, 0.5), Vec3(4, 3, 1.5));
        CollisionWorld tallWorld;
        worldOf(tall, tallWorld);
        Walker blocked(tallWorld);
        blocked.spawn(Vec3(0, 0, 0.5));
        walkFor(blocked, 2, 1);
        CHECK(blocked.feet().x < 2 - 0.14 && near(blocked.feet().z, 0.5, 0.01));

        // A 0.6 m ledge: too high to step, reachable with a jump.
        Mesh ledge;
        floorMesh(ledge);
        solidBox(ledge, Vec3(2, -3, 0.5), Vec3(4, 3, 1.1));
        CollisionWorld ledgeWorld;
        worldOf(ledge, ledgeWorld);
        Walker j(ledgeWorld);
        j.spawn(Vec3(0, 0, 0.5));
        walkFor(j, 2, 1);
        CHECK(near(j.feet().z, 0.5, 0.01));
        walkFor(j, 0.05, 1, 0, true);
        for (int i = 0; i < 300 && (i < 5 || !j.grounded()); ++i) walkFor(j, 0.01, 1);
        CHECK(j.feet().x > 2 && near(j.feet().z, 1.1, 0.02));
    });
    test("walker: walks slopes up to the limit and follows them down", [&] {
        auto ramp = [](Mesh& m, double degrees) {
            const double run = 4 / std::tan(degrees * kPi / 180);
            m.groundFacesDown = false;
            m.viewHint = Vec3(0, 0, 100);
            m.drawPolyline({{1, -5, 0.5}, {1 + run, -5, 4.5}, {1 + run, 5, 4.5}, {1, 5, 0.5}}, true);
        };
        Mesh gentle;
        floorMesh(gentle);
        ramp(gentle, 30);
        CollisionWorld gw;
        worldOf(gentle, gw);
        Walker up(gw);
        up.spawn(Vec3(0, 0, 0.5));
        walkFor(up, 2.5, 1);
        CHECK(up.feet().z > 2.0);
        CHECK(up.grounded());
        // Standing on the slope it does not creep.
        walkFor(up, 0.3, 0);
        const Vec3 rest = up.feet();
        walkFor(up, 3, 0);
        CHECK((up.feet() - rest).length() < 1e-3);
        // Downhill it stays on the ground instead of hopping.
        up.setYaw(kPi);
        bool alwaysGrounded = true;
        for (int i = 0; i < 40; ++i) {
            walkFor(up, 0.02, 1);
            alwaysGrounded = alwaysGrounded && up.grounded();
        }
        CHECK(alwaysGrounded);

        Mesh steep;
        floorMesh(steep);
        ramp(steep, 70);
        CollisionWorld sw;
        worldOf(steep, sw);
        Walker no(sw);
        no.spawn(Vec3(0, 0, 0.5));
        walkFor(no, 4, 1);
        CHECK(no.feet().z < 1.2);
    });
    test("walker: walks off an edge and falls; floor below everything", [&] {
        Mesh m;
        solidBox(m, Vec3(-2, -2, 3), Vec3(2, 2, 4));
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 4));
        walkFor(w, 0.2, 0);
        CHECK(w.grounded() && near(w.feet().z, 4, 0.01));
        walkFor(w, 3, 1);
        CHECK(w.feet().x > 2);
        CHECK(near(w.feet().z, 0, 0.01)); // landed on the ground plane
        CHECK(w.grounded());
        // Empty models still have the ground.
        CollisionWorld empty;
        empty.build();
        Walker e(empty);
        e.spawn(Vec3(5, 5, 1));
        walkFor(e, 2, 1);
        CHECK(near(e.feet().z, 0, 0.01));

        Mesh pit;
        solidBox(pit, Vec3(-2, -2, -5), Vec3(2, 2, -4));
        CollisionWorld pw;
        worldOf(pit, pw);
        CHECK(near(pw.floorZ(), -5));
    });
    test("walker: head hits a ceiling; a low gap keeps it out", [&] {
        Mesh m;
        floorMesh(m);
        // A ceiling plate 2.1 m above the floor.
        solidBox(m, Vec3(-5, -5, 2.6), Vec3(5, 5, 3));
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(0, 0, 0.5));
        walkFor(w, 0.2, 0);
        walkFor(w, 0.05, 0, 0, true);
        double top = 0;
        for (int i = 0; i < 60; ++i) {
            walkFor(w, 0.01, 0);
            top = std::max(top, w.feet().z + w.params().height);
        }
        CHECK(top <= 2.6 + 1e-3);
        walkFor(w, 1, 0);
        CHECK(w.grounded() && near(w.feet().z, 0.5, 0.01));

        Mesh gap;
        floorMesh(gap);
        solidBox(gap, Vec3(2, -5, 2.0), Vec3(4, 5, 3)); // only 1.5 m of room under it
        CollisionWorld gw;
        worldOf(gap, gw);
        Walker g(gw);
        g.spawn(Vec3(0, 0, 0.5));
        walkFor(g, 3, 1);
        CHECK(g.feet().x < 2);
    });
    test("walker: collides with moved component instances, not hidden ones", [&] {
        Document d;
        solidBox(d.mesh(), Vec3(0, 0, 0), Vec3(1, 1, 3));
        Selection all;
        all.faces = allFaces(d.mesh());
        Id a = makeComponent(d.state, all, "Post");
        Id b = cloneInstance(d.state, a);
        d.state.instances[a].xf = Mat4::translation(Vec3(5, -0.5, 0));
        d.state.instances[b].xf = Mat4::translation(Vec3(-6, -0.5, 0));
        d.state.instances[b].hidden = true;
        CollisionWorld world;
        world.buildFromModel(d.state);
        Walker w(world);
        w.spawn(Vec3(0, 0, 0));
        walkFor(w, 3, 1);
        CHECK(w.feet().x < 5 - 0.14);
        Walker back(world);
        back.spawn(Vec3(0, 0, 0));
        back.setYaw(kPi);
        walkFor(back, 3, 1);
        CHECK(back.feet().x < -7);
    });
    test("walker: walks through what doesn't collide, and all inside it", [&] {
        Document d;
        solidBox(d.mesh(), Vec3(0, 0, 0), Vec3(1, 1, 3));
        Selection all;
        all.faces = allFaces(d.mesh());
        Id a = makeComponent(d.state, all, "Bush");
        Id b = cloneInstance(d.state, a);
        d.state.instances[a].xf = Mat4::translation(Vec3(5, -0.5, 0));
        d.state.instances[a].collides = false;   // (only seen: walked through)
        d.state.instances[b].xf = Mat4::translation(Vec3(-6, -0.5, 0));   // (the same component, solid)
        CollisionWorld world;
        world.buildFromModel(d.state);
        Walker w(world);
        w.spawn(Vec3(0, 0, 0));
        walkFor(w, 3, 1);
        CHECK(w.feet().x > 6.5);
        Walker back(world);
        back.spawn(Vec3(0, 0, 0));
        back.setYaw(kPi);
        walkFor(back, 3, 1);
        CHECK(back.feet().x > -6 + 0.14 - 1e-6 && back.feet().x < -4.5);
        bool solidSeen = false, passSeen = false;
        for (const PlacedInstance& p : placedInstances(d.state)) (p.collides ? solidSeen : passSeen) = true;
        CHECK(solidSeen && passSeen);
    });
    test("bake: the sun's shadow under a box, the sky darkened beside it, a chart for every face", [&] {
        Document d;
        rect(d.mesh(), -5, -5, 5, 5, 0);   // (a floor 10 m across)
        Mesh boxM;
        solidBox(boxM, Vec3(-1, -1, 0), Vec3(1, 1, 2));
        Selection none;
        // (the box a component of its own, placed at the middle: its faces under an instance)
        for (const Face& f : boxM.faces) (void)f;
        Mesh& m = d.mesh();
        solidBox(m, Vec3(-1, -1, 0.001), Vec3(1, 1, 2));
        Selection boxSel;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faces[f].outer.size() == 4 && std::fabs(m.pos(m.faces[f].outer[0]).z) + std::fabs(m.pos(m.faces[f].outer[2]).z) > 0.002)
                boxSel.faces.insert(f);
        const Id inst = makeComponent(d.state, boxSel, "Box");
        BakeSettings bs;
        bs.sun = Vec3(0, 0, 1), bs.texelsPerMeter = 4, bs.sunRays = 4, bs.skyRays = 32, bs.skyDistance = 2, bs.pageSize = 512;
        BakeData out;
        std::string err;
        CHECK(bakeShadows(d.state, bs, out, {}, &err));
        CHECK(!out.pages.empty() && out.signature == bakeSignature(d.state));
        // the floor's chart: what a point on it gets
        auto at = [&](const Vec3& p) {
            for (const BakeChart& c : out.charts) {
                if (c.instance != kNone) continue;
                const Mesh& fm = d.state.mesh;
                const Face& F = fm.faces[c.face];
                if (std::fabs(F.normal.z) < 0.9 || std::fabs(fm.pos(F.outer[0]).z) > 1e-6) continue;   // (the floor: either way up)
                const double u = (p - c.origin).dot(c.u), v = (p - c.origin).dot(c.v);
                if (u < 0 || v < 0 || u > 1 || v > 1) continue;
                const int x = std::clamp((int)(u * out.pageSize), 0, out.pageSize - 1), y = std::clamp((int)(v * out.pageSize), 0, out.pageSize - 1);
                const uint8_t* px = &out.pages[(size_t)c.page][((size_t)y * out.pageSize + x) * 4];
                return std::pair<int, int>(px[0], px[1]);
            }
            return std::pair<int, int>(-1, -1);
        };
        const auto under = at(Vec3(0, 0, 0)), open = at(Vec3(4, 4, 0)), beside = at(Vec3(1.15, 0, 0));
        CHECK(under.first >= 0 && under.first < 30);          // (in the box's shadow)
        CHECK(open.first > 230 && open.second > 230);          // (in the open: sun and sky)
        CHECK(beside.second >= 0 && beside.second < open.second - 40);   // (at the box's foot: less of the sky)
        // every face has its chart, the box's under its instance
        int boxCharts = 0;
        for (const BakeChart& c : out.charts) boxCharts += c.instance == inst;
        CHECK(boxCharts >= 5 && out.chart(inst, inst, out.charts.back().face) != nullptr);
        // moved: stale
        d.state.instances[inst].xf = Mat4::translation(Vec3(2, 0, 0));
        CHECK(bakeSignature(d.state) != out.signature);
    });
    test("walker: terrain from the noise effect is walkable", [&] {
        Mesh m;
        floorMesh(m, 15);
        NoiseParams n;
        n.x = n.y = false;
        n.amount = 0.3;
        n.scale = 4;
        n.octaves = 2;
        n.detail = 0.5;
        CHECK(effectNoise(m, allFaces(m), n));
        CollisionWorld world;
        worldOf(m, world);
        Walker w(world);
        w.spawn(Vec3(-10, 0, 2));
        walkFor(w, 1, 0);
        CHECK(w.grounded());
        walkFor(w, 5, 1);
        CHECK(w.feet().x > 0);
        CHECK(w.feet().z > 0.5 - 0.4 && w.feet().z < 0.5 + 0.4);
    });

    // ---- bend -----------------------------------------------------------------
    // Straight stairs along +X, 1 m wide along Y, as one closed solid.
    auto stairs = [&](Mesh& m, int steps, double run, double rise, double width = 1.0) {
        m.groundFacesDown = false;
        m.viewHint = Vec3(0, -10, 2);
        std::vector<Vec3> p{{0, 0, 0}};
        for (int i = 0; i < steps; ++i) {
            p.push_back({i * run, 0, (i + 1) * rise});
            p.push_back({(i + 1) * run, 0, (i + 1) * rise});
        }
        p.push_back({steps * run, 0, 0});
        m.drawPolyline(p, true);
        Id f = onlyFace(m);
        m.pushPull(f, width * (m.faces[f].normal.y > 0 ? 1 : -1));
    };
    test("bend: the mapping keeps length, stays put before, rigid after", [&] {
        BendParams b;
        CHECK(makeBend(Vec3(1, 0, 0), Vec3(5, 0, 7), Vec3(0, 0, 1), kPi / 2, 0, b));
        CHECK(near(b.length, 4) && near(b.dir.x, 1) && near(b.dir.z, 0));
        CHECK_EQ(b.segmentCount(), 12);
        CHECK(b.apply(Vec3(0.5, 3, 2)).nearlyEquals(Vec3(0.5, 3, 2)));
        // A quarter circle turning +X towards +Y, radius 4/(pi/2).
        const double R = 8 / kPi;
        CHECK(b.apply(Vec3(5, 0, 2)).nearlyEquals(Vec3(1 + R, R, 2), 1e-9));
        CHECK(b.apply(Vec3(3, 0, 0)).nearlyEquals(Vec3(1 + R * std::sin(kPi / 4), R - R * std::cos(kPi / 4), 0), 1e-9));
        // Past the end: straight on along +Y.
        CHECK(b.apply(Vec3(6, 0, 0)).nearlyEquals(Vec3(1 + R, R + 1, 0), 1e-9));
        // Across: the outside of the turn gets longer, the inside shorter.
        CHECK(b.apply(Vec3(5, -1, 0)).nearlyEquals(Vec3(1 + R + 1, R, 0), 1e-9));
        // Negative angles turn the other way; no angle changes nothing.
        b.angle = -kPi / 2;
        CHECK(b.apply(Vec3(5, 0, 0)).nearlyEquals(Vec3(1 + R, -R, 0), 1e-9));
        b.angle = 0;
        CHECK(b.apply(Vec3(5, 2, 9)).nearlyEquals(Vec3(5, 2, 9)));
        CHECK(!makeBend(Vec3(0, 0, 0), Vec3(0, 0, 5), Vec3(0, 0, 1), 1, 0, b));
    });
    test("bend: straight stairs become a quarter-circle staircase", [&] {
        Mesh m;
        const int steps = 12;
        const double run = 0.3, rise = 0.18;
        stairs(m, steps, run, rise);
        CHECK(isSolid(m));
        const double v0 = solidVolume(m);
        // The stretch is the stairs' run, slanting up with them; the arc is 3.6 m long.
        BendParams b;
        CHECK(makeBend(Vec3(0, 0, 0), Vec3(steps * run, 0, steps * rise), Vec3(0, 0, 1), kPi / 2, 0, b));
        EffectResult r;
        std::string why;
        CHECK(effectBend(m, allFaces(m), nullptr, b, &r, &why));
        CHECK(isSolid(m, &why));
        // Pappus: the stairs lie on the inside of the turn, 0.5 m from the line
        // bent, whose length is kept. Straight arc pieces take off a little more.
        const double R0 = steps * run / (kPi / 2);
        const double expected = v0 * (1 - 0.5 / R0);
        CHECK(std::fabs(solidVolume(m) - expected) / expected < 0.01);
        CHECK(!r.faces.empty());
        // Every tread stays one single horizontal face at its own height.
        std::map<int, int> treads;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive || m.faces[f].normal.z < 0.999) continue;
            ++treads[(int)std::lround(m.facePlane(f).d / rise)];
        }
        CHECK_EQ((int)treads.size(), steps);
        for (const auto& [level, count] : treads) CHECK_EQ(count, 1);
        CHECK(worstWarp(m) < 1e-6);
        // Height is unchanged; the top end now faces along +Y, on the quarter circle.
        Vec3 mn, mx;
        bool any;
        m.bounds(mn, mx, any);
        CHECK(near(mx.z, steps * rise) && near(mn.z, 0));
        const double R = steps * run / (kPi / 2);
        CHECK(m.findVertex(Vec3(R, R, steps * rise), 1e-6) != kNone);
        CHECK(m.findVertex(Vec3(R, R, 0), 1e-6) != kNone);
        CHECK(m.findVertex(Vec3(0, 0, 0), 1e-6) != kNone);
        // All vertices of the y = 0 side lie on the circle: radius R around (0, R),
        // and those of the y = 1 side on the circle inside it.
        for (const Vertex& v : m.vertices) {
            if (!v.alive) continue;
            const double fromCentre = (Vec3(v.p.x, v.p.y, 0) - Vec3(0, R, 0)).length();
            CHECK(near(fromCentre, R, 1e-6) || near(fromCentre, R - 1, 1e-6));
        }
        // Sides curve smoothly: no hard edges between their strips, a tread's edges stay.
        int softEdges = 0;
        for (const Edge& E : m.edges)
            if (E.alive && E.soft) ++softEdges;
        CHECK(softEdges > 12);
        // Far fewer polygons than triangles: flat pieces merged.
        CHECK(m.aliveFaceCount() < 150);
    });
    test("bend: the bent stairs are walkable", [&] {
        Mesh m;
        const int steps = 12;
        const double run = 0.3, rise = 0.18;
        stairs(m, steps, run, rise, 1.5);
        BendParams b;
        CHECK(makeBend(Vec3(0, 0, 0), Vec3(steps * run, 0, 0), Vec3(0, 0, 1), kPi / 2, 0, b));
        CHECK(effectBend(m, allFaces(m), nullptr, b));
        CollisionWorld world;
        ModelState st;
        st.mesh = m;
        world.buildFromModel(st);
        // Starts in front of the stairs and walks the middle of the curve (y = 0.75 straight,
        // the side of the turn away from the centre is -Y).
        Walker w(world);
        w.spawn(Vec3(-1, 0.75, 0));
        w.setYaw(0);
        const double R = b.radius() - 0.75;
        WalkInput in;
        in.forward = 1;
        for (int i = 0; i < 500; ++i) {
            const Vec3 q = w.feet();
            // Tangent of the circle around (0, b.radius()) at this point.
            if (q.x > 0) {
                const double a = std::atan2(q.x, b.radius() - q.y);
                if (a < kPi / 2) w.setYaw(a);
                else w.setYaw(kPi / 2);
            }
            w.advance(0.01, in);
            if (q.z > steps * rise - 0.01) break;
        }
        CHECK(w.feet().z > steps * rise - 0.05);
        CHECK(R > 0);
    });
    test("bend: selection, neighbours, components, loose lines, limits", [&] {
        // Only part of a box: the rest stays and all stays connected.
        Mesh box;
        solidBox(box, Vec3(0, 0, 0), Vec3(4, 1, 1));
        std::set<Id> top;
        for (Id f = 0; f < (Id)box.faces.size(); ++f)
            if (box.faces[f].alive && box.faces[f].normal.z > 0.9) top.insert(f);
        BendParams b;
        CHECK(makeBend(Vec3(1, 0, 1), Vec3(3, 0, 1), Vec3(0, 1, 0), 0.3, 0, b));
        CHECK(effectBend(box, top, nullptr, b));
        CHECK(isSolid(box));

        // Around a horizontal axis: a beam bent upwards stays closed, its end rises.
        Mesh beam;
        solidBox(beam, Vec3(0, 0, 0), Vec3(4, 1, 1));
        BendParams up;
        CHECK(makeBend(Vec3(1, 0, 0), Vec3(3, 0, 0), Vec3(0, 1, 0), kPi / 3, 0, up));
        const Vec3 tip = up.apply(Vec3(4, 0, 0));
        CHECK(effectBend(beam, allFaces(beam), nullptr, up));
        CHECK(isSolid(beam));
        CHECK(std::fabs(tip.z) > 1);
        CHECK(beam.findVertex(tip, 1e-6) != kNone);
        CHECK(worstWarp(beam) < 1e-6);

        // Too tight: inside the arc's centre it would turn inside out, nothing changes.
        Mesh tight;
        solidBox(tight, Vec3(0, -5, 0), Vec3(1, 5, 1));
        const int faces0 = tight.aliveFaceCount();
        BendParams t;
        CHECK(makeBend(Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 0, 1), kPi, 0, t));
        std::string err;
        CHECK(!effectBend(tight, allFaces(tight), nullptr, t, nullptr, &err));
        CHECK(!err.empty());
        CHECK_EQ(tight.aliveFaceCount(), faces0);

        // Loose line: cut into the arc's segments, ends on the arc.
        Mesh line;
        line.drawLine(Vec3(0, 0, 0), Vec3(4, 0, 0));
        std::set<Id> edges;
        for (Id e = 0; e < (Id)line.edges.size(); ++e)
            if (line.edges[e].alive) edges.insert(e);
        BendParams arc;
        CHECK(makeBend(Vec3(0, 0, 0), Vec3(4, 0, 0), Vec3(0, 0, 1), kPi / 2, 8, arc));
        EffectResult r;
        CHECK(effectBend(line, {}, &edges, arc, &r));
        CHECK_EQ(line.aliveEdgeCount(), 8);
        CHECK_EQ((int)r.edges.size(), 8);
        const double R = arc.radius();
        CHECK(line.findVertex(Vec3(R, R, 0), 1e-6) != kNone);
        for (const Vertex& v : line.vertices)
            if (v.alive) CHECK(near((v.p - Vec3(0, R, 0)).length(), R, 1e-9));

        // Materials stay.
        Mesh mat;
        solidBox(mat, Vec3(0, 0, 0), Vec3(4, 1, 1));
        for (Face& F : mat.faces)
            if (F.alive) F.front.material = 7;
        CHECK(effectBend(mat, allFaces(mat), nullptr, up));
        for (const Face& F : mat.faces)
            if (F.alive) CHECK_EQ(F.front.material, 7);

        // A component with a copy: only the selected one bends.
        Document d;
        stairs(d.mesh(), 4, 0.3, 0.18);
        Selection all;
        all.faces = allFaces(d.mesh());
        Id a = makeComponent(d.state, all, "Stairs");
        Id c = cloneInstance(d.state, a);
        d.state.instances[c].xf = Mat4::translation(Vec3(10, 0, 0));
        const Id shared = d.state.instances[c].def;
        const int defFaces = d.state.defs[shared].mesh.aliveFaceCount();
        Selection sel;
        sel.instances.insert(a);
        BendParams s;
        CHECK(makeBend(Vec3(0, 0, 0), Vec3(1.2, 0, 0), Vec3(0, 0, 1), kPi / 4, 0, s));
        CHECK(applyBend(d.state, sel, s));
        CHECK(d.state.instances[a].def != shared);
        CHECK_EQ(d.state.defs[shared].mesh.aliveFaceCount(), defFaces);
        CHECK(isSolid(d.state.defs[d.state.instances[a].def].mesh));
    });

    // ---- position texture -----------------------------------------------------
    auto uvAt = [](const TexMap& t, const Vec3& p) {
        const Vec3 d = p - t.origin;
        return Vec2(d.dot(t.u), d.dot(t.v));
    };
    auto sameUv = [&](const Vec2& a, const Vec2& b) { return near(a.x, b.x, 1e-9) && near(a.y, b.y, 1e-9); };
    test("texture: explicit map equals the default projection", [&] {
        Mesh m;
        solidBox(m, Vec3(0, 0, 0), Vec3(2, 3, 1));
        Material mat;
        mat.texture.data = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1});
        mat.texture.worldWidth = 0.5;
        mat.texture.worldHeight = 2;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive) continue;
            for (bool front : {true, false}) {
                const TexMap t = explicitTexMap(m.faces[f], front, &mat);
                for (Id v : m.faceVertices(f)) {
                    const Vec2 want = faceTexCoord(m.faces[f], front, m.pos(v), &mat);
                    CHECK(sameUv(uvAt(t, m.pos(v)), want));
                }
            }
        }
    });
    test("texture: each move shows the image where it should", [&] {
        TexMap base;
        base.valid = true;
        base.origin = Vec3(1, 2, 0);
        base.u = Vec3(2, 0, 0);
        base.v = Vec3(0, 0.5, 0);
        const Vec3 p(3, 5, 0);
        auto check = [&](const UvAffine& moved) {
            TexMap t = base;
            CHECK(moveTexMap(t, moved));
            // What showed at uv now shows at the place moved(uv) occupied.
            for (Vec2 uv : {Vec2(0, 0), Vec2(1, 0), Vec2(0.3, 0.7), Vec2(-2, 5)}) {
                const Vec2 to = moved.apply(uv);
                const Vec3 world = base.origin + Vec3(to.x / 2, to.y / 0.5, 0);
                CHECK(sameUv(uvAt(t, world), uv));
            }
            (void)p;
        };
        check(UvAffine::translate(0.25, -3));
        check(UvAffine::scaleAbout(Vec2(1, 1), 2, 0.5));
        check(UvAffine::scaleAbout(Vec2(0, 0), -1, 1)); // mirrored
        check(UvAffine::shearAbout(Vec2(0.5, 0), 0.8, true));
        check(UvAffine::shearAbout(Vec2(0, 0.5), -0.4, false));
        // Undoes itself.
        const UvAffine a = UvAffine::shearAbout(Vec2(1, 2), 0.3, true);
        TexMap t = base;
        CHECK(moveTexMap(t, a));
        CHECK(moveTexMap(t, a.inverse()));
        for (Vec3 q : {Vec3(0, 0, 0), Vec3(4, 1, 0)}) CHECK(sameUv(uvAt(t, q), uvAt(base, q)));
        // Collapsing is refused; the map stays.
        t = base;
        CHECK(!moveTexMap(t, UvAffine::scaleAbout(Vec2(0, 0), 0, 1)));
        CHECK(t.u.nearlyEquals(base.u));
    });
    test("texture: rotation turns in the world whatever the proportions", [&] {
        TexMap base; // a tile 4 m wide and 1 m high, on the ground
        base.valid = true;
        base.u = Vec3(0.25, 0, 0);
        base.v = Vec3(0, 1, 0);
        PlaneTexMap plane;
        CHECK(plane.set(base, Vec3(0, 0, 1), Vec3(1, 1, 0)));
        CHECK(near(plane.lengthU(), 4) && near(plane.lengthV(), 1));
        const Vec3 q(3, -2, 0);
        CHECK(plane.pointAt(plane.uvAt(q)).nearlyEquals(q, 1e-9));
        const Vec2 c(0.5, 0.5); // world (2, 0.5)
        const UvAffine r = plane.rotationAbout(c, kPi / 2);
        // The tile's right middle, 2 m east of the centre, lands 2 m north of it.
        const Vec2 to = r.apply(Vec2(1, 0.5));
        CHECK(plane.pointAt(to).nearlyEquals(Vec3(2, 2.5, 0), 1e-9));
        // Lengths stay, right angles stay, in the world.
        TexMap t = base;
        CHECK(moveTexMap(t, r));
        CHECK(near(t.u.dot(t.v), 0, 1e-9));
        CHECK(near(1 / t.u.length(), 4, 1e-9) && near(1 / t.v.length(), 1, 1e-9));
        CHECK(near(plane.angleOf(c, Vec3(2, 5, 0)), kPi / 2, 1e-9));
    });

    test("materials: map names", [] {
        CHECK(guessMapSlot("oak_Roughness_2k.png") == MapRoughness);
        CHECK(guessMapSlot("/tmp/wood_floor/Wood-Normal.jpg") == MapNormal);
        CHECK(guessMapSlot("woodNormalGL.png") == MapNormal);
        CHECK(guessMapSlot("brick_albedo.png") == MapSlotCount);
        CHECK(guessMapSlot("rock_AO.tga") == MapOcclusion);
        CHECK(guessMapSlot("metal_plate_Metalness.png") == MapMetallic);
        CHECK(guessMapSlot("x_disp.png") == MapHeight);
        CHECK(guessMapSlot("holiday.jpg") == -1);
        CHECK(guessMapSlot("broadcast.png") == -1); // "ao" and "col" only count as whole words
    });

    test("materials: shader properties", [] {
        const auto p = parseShaderProps(
            "uniform float _Speed;  // range(0, 10) default(2.5)\n"
            "  uniform vec3 _Tint; // color default(1, 0.5, 0.25)\r\n"
            "uniform vec2 _Offset;\n"
            "uniform sampler2D _Mask;\n"
            "uniform float _Bad; // range(a,b) default(zz)\n"
            "void surface(inout Surface s) { float uniform_like = 1.0; }\n");
        CHECK(p.size() == 4);
        CHECK(p[0].name == "_Speed" && p[0].components == 1 && p[0].max == 10 && p[0].def[0] == 2.5f);
        CHECK(p[1].name == "_Tint" && p[1].isColor && p[1].components == 3 && p[1].def[1] == 0.5f);
        CHECK(p[2].name == "_Offset" && p[2].components == 2 && !p[2].isColor);
        CHECK(p[3].name == "_Bad" && p[3].max > p[3].min);
    });

    test("materials: advanced flag, tile size, comparison", [] {
        Material m;
        CHECK(!m.advanced() && !m.blended());
        double w, h;
        m.tileSize(w, h);
        CHECK(w == 1 && h == 1);
        auto bytes = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3});
        m.maps[MapNormal].tex.data = bytes;
        m.maps[MapNormal].tex.worldWidth = 2;
        m.maps[MapNormal].tex.worldHeight = 3;
        CHECK(m.advanced());
        m.tileSize(w, h);
        CHECK(w == 2 && h == 3); // no base image: the map decides
        m.setTileSize(4, 5);
        m.tileSize(w, h);
        CHECK(w == 4 && h == 5);
        Material a = m;
        a.maps[MapNormal].tex.data = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1, 2, 3});
        CHECK(sameMaterial(a, m)); // equal bytes in another buffer
        a.maps[MapNormal].strength = 0.5f;
        CHECK(!sameMaterial(a, m));
        Material b = m;
        b.maps[MapOpacity].tex.data = bytes;
        CHECK(b.blended() && !sameMaterial(b, m));
        Material sh;
        sh.shader = "x";
        CHECK(!sh.advanced() && !sh.customShader()); // written but switched off
        sh.shaderOn = true;
        CHECK(sh.advanced() && sh.customShader());
    });

    test("scene objects: names and selection", [] {
        Document d;
        SceneObject o;
        Id a = d.addObject(o), b = d.addObject(o);
        CHECK(d.state.objects[a].name == "Point Light" && d.state.objects[b].name == "Point Light 2");
        o.kind = SceneObject::ViewCamera;
        CHECK(d.state.objects[d.addObject(o)].name == "Camera");
        d.selection.objects = {a, b, 99};
        CHECK(d.selection.count() == 3 && !d.selection.empty());
        d.beginOp("Erase");
        d.state.objects[a].alive = false;
        d.commitOp();
        CHECK(d.selection.objects == std::set<Id>{b}); // the deleted and the invalid are gone
        d.undo();
        CHECK(d.state.objects[a].alive);
    });

    test("components: extract and import a definition", [] {
        Document d;
        Mesh& m = d.mesh();
        m.drawPolyline({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, true);
        Material unused, used;
        unused.name = "Unused";
        used.name = "Used";
        used.pbr = true;
        d.addMaterial(unused);
        const Id mid = d.addMaterial(used);
        Selection s;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) {
                m.faces[f].front.material = mid;
                s.faces.insert(f);
            }
        const Id inst = makeComponent(d.state, s, "Tile");
        const Id def = d.state.instances[inst].def;
        ModelState pre = extractDefinition(d.state, def);
        CHECK(pre.defs.size() == 1 && pre.instances.size() == 1 && pre.materials.size() == 1);
        CHECK(pre.materials[0].name == "Used");
        bool mapped = false;
        for (const Face& f : pre.defs[0].mesh.faces) mapped = mapped || (f.alive && f.front.material == 0);
        CHECK(mapped);
        CHECK(pre.instances[0].xf.isIdentity());

        Document other;
        Material first;
        first.name = "Something else";
        other.addMaterial(first);
        const Id d0 = importDefinition(other, pre, 0);
        CHECK(d0 == 0 && other.state.materials.size() == 2);
        bool remapped = false;
        for (const Face& f : other.state.defs[0].mesh.faces) remapped = remapped || (f.alive && f.front.material == 1);
        CHECK(remapped);
        // Placing it again reuses the definition and its materials.
        CHECK(importDefinition(other, pre, 0) == d0);
        CHECK(other.state.defs.size() == 1 && other.state.materials.size() == 2);
        // With a different identity the equal material is still merged.
        ModelState variant = pre;
        variant.defs[0].uid = "another";
        CHECK(importDefinition(other, variant, 0) == 1);
        CHECK(other.state.materials.size() == 2);
        CHECK(importDefinition(other, pre, 5) == kNone);
    });

    test("animation: rigid fit and screw motion", [&] {
        // A door 1 m wide hinged on the Z axis through (2, 3): a quarter turn.
        const std::vector<Vec3> rest = {{2, 3, 0}, {3, 3, 0}, {3, 3, 2}, {2, 3, 2}};
        std::vector<Vec3> open = {{2, 3, 0}, {2, 4, 0}, {2, 4, 2}, {2, 3, 2}};
        double residual = 1;
        const Mat4 fit = fitRigid(rest, open, &residual);
        CHECK(residual < 1e-9);
        for (size_t i = 0; i < rest.size(); ++i) CHECK(fit.transformPoint(rest[i]).nearlyEquals(open[i], 1e-9));
        // Half way the free edge is on the arc, not on the straight line between.
        const Mat4 half = interpolateRigid(Mat4(), fit, 0.5);
        const Vec3 edge = half.transformPoint(Vec3(3, 3, 1));
        CHECK(near((edge - Vec3(2, 3, 1)).length(), 1.0, 1e-9));
        CHECK(edge.nearlyEquals(Vec3(2 + std::sqrt(0.5), 3 + std::sqrt(0.5), 1), 1e-9));
        CHECK(half.transformPoint(Vec3(2, 3, 1)).nearlyEquals(Vec3(2, 3, 1), 1e-9)); // the hinge stays put
        CHECK(interpolateRigid(Mat4(), fit, 0).isIdentity());
        CHECK(interpolateRigid(Mat4(), fit, 1).transformPoint(rest[1]).nearlyEquals(open[1], 1e-9));
        // Between two non-identity poses.
        const Mat4 from = Mat4::translation(Vec3(5, 0, 0));
        CHECK(interpolateRigid(from, Mat4::translation(Vec3(5, 0, 4)), 0.25).transformPoint(Vec3()).nearlyEquals(Vec3(5, 0, 1), 1e-9));
        // A half turn is handled, and a turn plus a slide.
        const Mat4 turn = Mat4::translation(Vec3(1, 0, 3)) * Mat4::rotation(Vec3(0, 0, 1), kPi);
        const Mat4 end = interpolateRigid(Mat4(), turn, 1);
        CHECK(end.transformPoint(Vec3(2, 5, 1)).nearlyEquals(turn.transformPoint(Vec3(2, 5, 1)), 1e-6));
        const Vec3 mid = interpolateRigid(Mat4(), turn, 0.5).transformPoint(Vec3(0.5, 0, 0));
        CHECK(near(mid.z, 1.5, 1e-6)); // half the slide
        // A scaled shape is no rigid motion.
        std::vector<Vec3> big;
        for (const Vec3& p : rest) big.push_back(p * 2.0);
        fitRigid(rest, big, &residual);
        CHECK(residual > 0.1);
        // Mirror-free fit of a flat, three-point set still works.
        const std::vector<Vec3> tri = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
        const Mat4 q = Mat4::rotation(Vec3(1, 0, 0), 0.7);
        std::vector<Vec3> tri2;
        for (const Vec3& p : tri) tri2.push_back(q.transformPoint(p));
        fitRigid(tri, tri2, &residual);
        CHECK(residual < 1e-9);
    });

    test("animation: states of a component", [&] {
        Document d;
        Mesh& m = d.mesh();
        m.drawPolyline({{1, 1, 0}, {2, 1, 0}, {2, 2, 0}, {1, 2, 0}}, true);
        Selection s;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) s.faces.insert(f);
        const Id inst = makeComponent(d.state, s, "Door");
        ModelState& st = d.state;
        const Id def = st.instances[inst].def;
        CHECK(!recordState(st, "CLOSED")); // nothing open
        d.state.instances[inst].xf = Mat4::translation(Vec3(10, 0, 0)) * d.state.instances[inst].xf;
        d.openComponent(inst);
        CHECK(recordState(st, "CLOSED"));
        CHECK(st.defs[def].states.size() == 1);
        // States are in the definition's own coordinates, not the world's.
        Vec3 mn(1e9, 1e9, 1e9);
        for (const Vec3& p : st.defs[def].states[0].pos) mn = Vec3(std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z));
        CHECK(mn.nearlyEquals(Vec3(0, 0, 0), 1e-9));
        std::set<Id> all;
        Mesh& open = st.activeMesh();
        for (Id v = 0; v < (Id)open.vertices.size(); ++v)
            if (open.vertices[v].alive) all.insert(v);
        open.transformVertices(all, Mat4::translation(Vec3(0, 0, 2)), false);
        CHECK(recordState(st, "UP"));
        CHECK(st.defs[def].states.size() == 2);
        CHECK(recordState(st, "UP")); // same name: updates it
        CHECK(st.defs[def].states.size() == 2 && findState(st.defs[def], "UP") == 1);
        CHECK(!recordState(st, ""));
        // Going to a state while open keeps world placement right.
        CHECK(applyState(st, def, "CLOSED"));
        Vec3 a, b;
        bool any = false;
        st.activeMesh().bounds(a, b, any);
        CHECK(a.nearlyEquals(Vec3(11, 1, 0), 1e-9));
        CHECK(!applyState(st, def, "NOPE"));
        CHECK(applyState(st, def, "UP"));
        d.closeComponent();
        CHECK(instanceBounds(st, inst, a, b));
        CHECK(near(a.z, 2, 1e-9));
        CHECK(applyState(st, def, "CLOSED")); // closed: in its own coordinates
        CHECK(instanceBounds(st, inst, a, b));
        CHECK(near(a.z, 0, 1e-9) && near(a.x, 11, 1e-9));
    });

    test("animation: parts of an entity", [&] {
        ModelState st;
        // Two separate pieces in one component: a frame that stays and a panel that swings.
        ComponentDef def;
        def.name = "Gate";
        def.mesh.drawPolyline({{0, 0, 0}, {1, 0, 0}, {1, 0, 2}, {0, 0, 2}}, true);
        def.mesh.drawPolyline({{5, 0, 0}, {6, 0, 0}, {6, 0, 2}, {5, 0, 2}}, true);
        CHECK(meshIslands(def.mesh).size() == 2);
        AnimState closed, open;
        closed.name = "CLOSED";
        open.name = "OPEN";
        const Mat4 swing = Mat4::translation(Vec3(5, 0, 0)) * Mat4::rotation(Vec3(0, 0, 1), kPi / 2) * Mat4::translation(Vec3(-5, 0, 0));
        for (Id v = 0; v < (Id)def.mesh.vertices.size(); ++v) {
            const Vec3 p = def.mesh.vertices[v].p;
            closed.verts.push_back(v);
            closed.pos.push_back(p);
            open.verts.push_back(v);
            open.pos.push_back(p.x >= 5 ? swing.transformPoint(p) : p);
        }
        def.states = {closed, open};
        st.defs.push_back(def);
        Instance in;
        in.def = 0;
        in.xf = Mat4::translation(Vec3(0, 7, 0));
        in.entity.classname = "func_door";
        st.instances.push_back(in);
        Instance plain;
        plain.def = 0;
        st.instances.push_back(plain);
        auto ents = prepareEntities(st);
        CHECK(ents.size() == 1 && ents[0].parts.size() == 2 && ents[0].states.size() == 2);
        CHECK(!st.instances[0].alive && st.instances[1].alive); // plain geometry stays as it is
        const AnimEntity& e = ents[0];
        CHECK(st.instances[e.parts[0].instance].dynamic && st.defs[e.parts[0].def].mesh.aliveFaceCount() == 1);
        poseEntity(st, e, 0, 1, 1.0);
        const AnimPart* panel = nullptr;
        const AnimPart* frame = nullptr;
        for (const AnimPart& p : e.parts) {   // (the panel: the piece beyond x = 5; each piece its own mesh)
            bool beyond = false;
            for (const Vertex& v : st.defs[p.def].mesh.vertices) beyond = beyond || (v.alive && v.p.x >= 5);
            (beyond ? panel : frame) = &p;
        }
        CHECK(st.defs[e.parts[0].def].mesh.vertices.size() < def.mesh.vertices.size());   // (only its own vertices)
        CHECK(panel && frame);
        if (panel && frame) {
            CHECK(st.instances[frame->instance].xf.isIdentity() == false); // the instance's place
            CHECK(st.instances[frame->instance].xf.transformPoint(Vec3(1, 0, 0)).nearlyEquals(Vec3(1, 7, 0), 1e-9));
            CHECK(st.instances[panel->instance].xf.transformPoint(Vec3(6, 0, 0)).nearlyEquals(Vec3(5, 8, 0), 1e-9));
            poseEntity(st, e, 0, 1, 0.5);
            const Vec3 mid = st.instances[panel->instance].xf.transformPoint(Vec3(6, 0, 0));
            CHECK(near((mid - Vec3(5, 7, 0)).length(), 1.0, 1e-9)); // on the arc
            CHECK(!poseEntity(st, e, 0, 0, 0)); // rigid parts leave the meshes alone
        }
        // A state that changes the shape blends the vertices instead.
        ModelState st2;
        ComponentDef def2 = def;
        for (Vec3& p : def2.states[1].pos) p = p * 2.0;
        st2.defs.push_back(def2);
        Instance in2;
        in2.def = 0;
        in2.entity.classname = "func_actor";
        st2.instances.push_back(in2);
        auto ents2 = prepareEntities(st2);
        CHECK(ents2[0].parts[0].deforms);
        CHECK(poseEntity(st2, ents2[0], 0, 1, 0.5));
        CHECK(poseEntity(st2, ents2[0], 0, 0, 0)); // and back to the rest shape
        // Collision bodies move with their transform and are hit by rays.
        CollisionWorld w;
        w.buildFromModel(st);
        const int body = w.addBody(st.defs[e.parts[0].def].mesh, st.instances[e.parts[0].instance].xf);
        CHECK(w.bodyCount() == 1 && !w.bodyTriangles(body).empty());
        double t = 0;
        int hit = -5;
        Vec3 mn, mx;
        w.bodyBounds(body, mn, mx);
        const Vec3 c = (mn + mx) * 0.5;
        CHECK(w.raycast(c + Vec3(0.05, -3, 0.1), Vec3(0, 1, 0), 10, t, hit) && hit == body);
        CHECK(!w.raycast(c + Vec3(0.05, -3, 0.1), Vec3(0, 1, 0), 1, t, hit));
        w.setBodyTransform(body, Mat4::translation(Vec3(0, 0, 100)));
        hit = -5;
        CHECK(!w.raycast(c + Vec3(0.05, -3, 0.1), Vec3(0, 1, 0), 10, t, hit) || hit != body);
    });

    test("components inside components", [&] {
        auto boxAt = [](Document& d, const Vec3& o, const char* name) {
            Mesh& m = d.mesh();
            std::set<Id> before;
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive) before.insert(f);
            m.drawPolyline({o, o + Vec3(1, 0, 0), o + Vec3(1, 1, 0), o + Vec3(0, 1, 0)}, true);
            Selection s;
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && !before.count(f)) s.faces.insert(f);
            return makeComponent(d.state, s, name);
        };
        Document d;
        ModelState& st = d.state;
        const Id handle = boxAt(d, Vec3(5, 0, 0), "Handle");
        const Id door = boxAt(d, Vec3(0, 0, 0), "Door");
        // A component made of components.
        Selection both;
        both.instances = {handle, door};
        const Id whole = makeComponent(st, both, "Whole");
        CHECK(whole != kNone && st.instances[whole].parent == kNone);
        const Id wholeDef = st.instances[whole].def;
        CHECK(st.instances[handle].parent == wholeDef && st.instances[door].parent == wholeDef);
        CHECK(childrenOf(st, wholeDef).size() == 2);
        Vec3 a, b;
        CHECK(instanceBounds(st, whole, a, b));
        CHECK(a.nearlyEquals(Vec3(0, 0, 0), 1e-9) && b.nearlyEquals(Vec3(6, 1, 0), 1e-9));
        CHECK(placedInstances(st).size() == 3);
        CHECK(flattenModel(st).aliveFaceCount() == 2);
        // Placed elsewhere, what is inside goes along, and copies share it.
        st.instances[whole].xf = Mat4::translation(Vec3(0, 10, 0));
        const Id copy = cloneInstance(st, whole);
        st.instances[copy].xf = Mat4::translation(Vec3(0, 20, 0));
        auto placedDoorAt = [&](Id root) {
            for (const PlacedInstance& p : placedInstances(st))
                if (p.root == root && p.inst == door) return p.xf.transformPoint(Vec3());
            return Vec3(-99, -99, -99);
        };
        CHECK(placedDoorAt(whole).nearlyEquals(Vec3(0, 10, 0), 1e-9) && placedDoorAt(copy).nearlyEquals(Vec3(0, 20, 0), 1e-9));
        // Nothing can go inside itself.
        CHECK(definitionContains(st, wholeDef, st.instances[door].def) && !definitionContains(st, st.instances[door].def, wholeDef));
        CHECK(canPlaceInActive(st, wholeDef));
        // Opening stacks: the frame, then the door in it.
        const ModelState closed = st;
        d.openComponent(whole);
        CHECK(st.editing == whole && st.activeDef() == wholeDef);
        CHECK(!canPlaceInActive(st, wholeDef) && canPlaceInActive(st, st.instances[door].def));
        CHECK(st.instances[door].xf.transformPoint(Vec3()).nearlyEquals(Vec3(0, 10, 0), 1e-9)); // world, for the tools
        d.selection.instances = {door};
        d.validateSelection();
        CHECK(d.selection.instances == std::set<Id>{door}); // what is inside can be selected now
        d.selection.instances = {whole};
        d.validateSelection();
        CHECK(d.selection.instances.empty());
        d.openComponent(door);
        CHECK(st.editing == door && st.outerOpen == std::vector<Id>{whole});
        Vec3 ma, mb;
        bool any = false;
        st.activeMesh().bounds(ma, mb, any);
        CHECK(ma.nearlyEquals(Vec3(0, 10, 0), 1e-9));
        CHECK(!canPlaceInActive(st, wholeDef) && !canPlaceInActive(st, st.instances[door].def));
        // The other copy's door still is where it belongs.
        bool otherOk = false;
        for (const PlacedInstance& p : placedInstances(st))
            if (p.inst == door && !p.active) otherOk = otherOk || p.xf.transformPoint(st.activeMesh().vertices[0].p).nearlyEquals(Vec3(0, 20, 0) + (st.activeMesh().vertices[0].p - Vec3(0, 10, 0)), 1e-9);
        CHECK(otherOk);
        d.closeComponent();
        CHECK(st.editing == whole && st.outerOpen.empty());
        d.closeComponent();
        CHECK(st.editing == kNone);
        CHECK(st.instances[door].xf.transformPoint(Vec3()).nearlyEquals(closed.instances[door].xf.transformPoint(Vec3()), 1e-9));
        // A state records where the components inside are.
        d.openComponent(whole);
        CHECK(recordState(st, "A"));
        CHECK(st.defs[wholeDef].states[0].children.size() == 2);
        st.instances[door].xf = Mat4::translation(Vec3(0, 0, 3)) * st.instances[door].xf;
        CHECK(recordState(st, "B"));
        CHECK(applyState(st, wholeDef, "A"));
        CHECK(near(st.instances[door].xf.at(2, 3), closed.instances[door].xf.at(2, 3), 1e-9));
        d.closeComponent();
        // Made unique, the copy gets its own contents.
        Document u = Document();
        u.state = st;
        makeUnique(u.state, {copy});
        const Id newDef = u.state.instances[copy].def;
        CHECK(newDef != wholeDef && childrenOf(u.state, newDef).size() == 2 && childrenOf(u.state, wholeDef).size() == 2);
        for (const auto& [id, xf] : u.state.defs[newDef].states[0].children) CHECK(u.state.instances[id].parent == newDef);
        // Exploded, they come out to the level it was on.
        Selection out;
        explodeInstance(u.state, copy, &out);
        CHECK(out.instances.size() == 2);
        for (Id i : out.instances) CHECK(u.state.instances[i].parent == kNone);
        CHECK(childrenOf(u.state, wholeDef).size() == 2);
        // Inside an open component, Make Component nests too.
        Document n;
        const Id outer = boxAt(n, Vec3(0, 0, 0), "Outer");
        n.openComponent(outer);
        const Id inner = boxAt(n, Vec3(0, 0, 2), "Inner");
        CHECK(inner != kNone && n.state.instances[inner].parent == n.state.activeDef());
        CHECK(n.state.instances[inner].xf.transformPoint(Vec3()).nearlyEquals(Vec3(0, 0, 2), 1e-9));
        n.closeComponent();
        CHECK(flattenModel(n.state).aliveFaceCount() == 2);
        // Extraction carries the tree.
        Material used;
        used.name = "Oak";
        const Id mid = d.addMaterial(used);
        for (Face& f : st.defs[st.instances[door].def].mesh.faces) f.front.material = mid;
        ModelState pre = extractDefinition(st, wholeDef);
        CHECK(pre.defs.size() == 3 && pre.instances.size() == 3 && pre.instances[0].def == 0 && pre.instances[0].parent == kNone);
        CHECK(pre.materials.size() == 1 && childrenOf(pre, 0).size() == 2);
        CHECK(pre.defs[0].states.size() == 2);
        for (const auto& [id, xf] : pre.defs[0].states[0].children) CHECK(id >= 0 && pre.instances[id].parent == 0);
        Document other;
        const Id imported = importDefinition(other, pre, 0);
        CHECK(other.state.defs.size() == 3 && other.state.instances.size() == 2 && other.state.materials.size() == 1);
        CHECK(childrenOf(other.state, imported).size() == 2);
        for (const auto& [id, xf] : other.state.defs[imported].states[0].children) CHECK(other.state.instances[id].parent == imported);
        CHECK(importDefinition(other, pre, 0) == imported && other.state.instances.size() == 2);
    });

    test("entities inside components and inside entities", [&] {
        // A frame (plain) holding a door (entity) holding a handle (plain), holding a lock (entity).
        ModelState st;
        auto plate = [&](const char* name, const Vec3& o) {
            ComponentDef d;
            d.name = name;
            d.mesh.drawPolyline({o, o + Vec3(1, 0, 0), o + Vec3(1, 0, 1), o + Vec3(0, 0, 1)}, true);
            st.defs.push_back(d);
            return (Id)st.defs.size() - 1;
        };
        const Id frame = plate("Frame", Vec3(-1, 0, 0)), doorDef = plate("Door", Vec3(0, 0, 0)), handleDef = plate("Handle", Vec3(0.5, 0, 0.5)), lockDef = plate("Lock", Vec3(0.7, 0, 0.7));
        Instance root;
        root.def = frame;
        root.xf = Mat4::translation(Vec3(100, 0, 0));
        st.instances.push_back(root);
        Instance door;
        door.def = doorDef;
        door.parent = frame;
        door.xf = Mat4::translation(Vec3(2, 0, 0));
        door.entity.classname = "func_door";
        st.instances.push_back(door);
        Instance handle;
        handle.def = handleDef;
        handle.parent = doorDef;
        st.instances.push_back(handle);
        Instance lock;
        lock.def = lockDef;
        lock.parent = handleDef;
        lock.entity.classname = "func_actor";
        st.instances.push_back(lock);
        // Door states: it rises by 2; the handle inside tilts up by 1 more.
        AnimState closed, open;
        closed.name = "CLOSED";
        open.name = "OPEN";
        for (Id v = 0; v < (Id)st.defs[doorDef].mesh.vertices.size(); ++v) {
            closed.verts.push_back(v);
            closed.pos.push_back(st.defs[doorDef].mesh.vertices[v].p);
            open.verts.push_back(v);
            open.pos.push_back(st.defs[doorDef].mesh.vertices[v].p + Vec3(0, 0, 2));
        }
        closed.children.emplace_back(2, Mat4());
        open.children.emplace_back(2, Mat4::translation(Vec3(0, 0, 3)));
        st.defs[doorDef].states = {closed, open};
        auto ents = prepareEntities(st);
        CHECK(ents.size() == 2);
        CHECK(!st.instances[0].alive);
        const int de = ents[0].props.classname == "func_door" ? 0 : 1, le = 1 - de;
        CHECK(ents[le].owner == de && ents[de].owner == -1);
        CHECK(ents[de].parts.size() == 2); // its own plate, and the handle
        // Everything that is shown is now flat: top level, no children below.
        CollisionWorld w;
        w.buildFromModel(st);
        CHECK(w.triangles().size() == 2); // only the frame is static
        auto setPose = [&](int a, int b, double t) {
            ents[de].poseA = a;
            ents[de].poseB = b;
            ents[de].poseT = t;
            poseEntity(st, ents[de], a, b, t);
            poseMounted(st, ents, de, [](int) {});
        };
        setPose(0, 0, 0);
        const Mat4 lockClosed = st.instances[ents[le].parts[0].instance].xf;
        CHECK(lockClosed.transformPoint(Vec3()).nearlyEquals(Vec3(102, 0, 0), 1e-9));
        setPose(1, 1, 0);
        CHECK(st.instances[ents[de].parts[0].instance].xf.transformPoint(Vec3()).nearlyEquals(Vec3(102, 0, 2), 1e-9));
        CHECK(st.instances[ents[de].parts[1].instance].xf.transformPoint(Vec3()).nearlyEquals(Vec3(102, 0, 3), 1e-9));
        CHECK(st.instances[ents[le].parts[0].instance].xf.transformPoint(Vec3()).nearlyEquals(Vec3(102, 0, 3), 1e-9)); // the lock rides along
        setPose(0, 1, 0.5);
        CHECK(st.instances[ents[le].parts[0].instance].xf.transformPoint(Vec3()).nearlyEquals(Vec3(102, 0, 1.5), 1e-9));
    });

    test("locked things are immutable: a step that changes them is undone", [&] {
        Document doc;
        ComponentDef d;
        d.name = "Crate";
        d.mesh.addVertex(Vec3(0, 0, 0));
        doc.state.defs.push_back(d);
        Instance a, b;
        a.def = b.def = 0;
        a.locked = true;
        doc.state.instances = {a, b};
        doc.state.mesh.addVertex(Vec3(1, 1, 1));
        std::string refused;
        doc.onRefused = [&](const std::string& why) { refused = why; };
        // deleting it, moving it: refused, as it was
        doc.beginOp("Erase");
        doc.state.instances[0].alive = false;
        CHECK(!doc.commitOp());
        CHECK(doc.state.instances[0].alive && !refused.empty() && !doc.canUndo());
        doc.beginOp("Move");
        doc.state.instances[0].xf = Mat4::translation(Vec3(1, 0, 0));
        CHECK(!doc.commitOp());
        CHECK(near(doc.state.instances[0].xf.at(0, 3), 0, 1e-12));
        // its definition, through the other copy: refused too
        doc.beginOp("Edit");
        doc.state.defs[0].mesh.vertices[0].p = Vec3(0, 0, 1);
        doc.state.defs[0].mesh.touch();
        CHECK(!doc.commitOp());
        CHECK(near(doc.state.defs[0].mesh.vertices[0].p.z, 0, 1e-12));
        // the unlocked copy moves; hiding the locked one, and unlocking it, are kept
        doc.beginOp("Move");
        doc.state.instances[1].xf = Mat4::translation(Vec3(2, 0, 0));
        CHECK(doc.commitOp());
        doc.beginOp("Hide");
        doc.state.instances[0].hidden = true;
        CHECK(doc.commitOp());
        // the loose geometry while locked: touched but the same is kept, changed is not
        doc.state.geometryLocked = true;
        doc.beginOp("Unhide All");
        doc.state.mesh.touch();
        CHECK(doc.commitOp());
        doc.beginOp("Move");
        doc.state.mesh.vertices[0].p = Vec3(2, 2, 2);
        doc.state.mesh.touch();
        CHECK(!doc.commitOp());
        CHECK(near(doc.state.mesh.vertices[0].p.x, 1, 1e-12));
        doc.beginOp("Unlock");
        doc.state.instances[0].locked = false;
        CHECK(doc.commitOp());
        doc.beginOp("Erase");
        doc.state.instances[0].alive = false;
        CHECK(doc.commitOp());
    });

    test("physics: falling, resting, sliding", [&] {
        // A cube as a mesh, its lowest corner at `o`.
        auto cube = [](const Vec3& o, double a) {
            Mesh m;
            const Vec3 p[8] = {o, o + Vec3(a, 0, 0), o + Vec3(a, a, 0), o + Vec3(0, a, 0),
                               o + Vec3(0, 0, a), o + Vec3(a, 0, a), o + Vec3(a, a, a), o + Vec3(0, a, a)};
            Id v[8];
            for (int i = 0; i < 8; ++i) v[i] = m.addVertexRaw(p[i]);
            const int F[6][4] = {{3, 2, 1, 0}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
            for (const auto& f : F) {
                std::vector<Id> loop;
                for (int k : f) loop.push_back(v[k]);
                for (int k = 0; k < 4; ++k) m.addEdgeRaw(loop[k], loop[(k + 1) % 4]);
                const Vec3 n = (p[f[1]] - p[f[0]]).cross(p[f[2]] - p[f[0]]).normalized();
                m.addFaceRaw(loop, {}, n);
            }
            m.touch();
            return m;
        };
        auto addCube = [&](PhysicsWorld& pw, CollisionWorld& w, const Vec3& o, double a, PhysicsParams params = {}) {
            const int c = w.addBody(cube(o, a), Mat4());
            return pw.addBody(params, {c}, w);
        };
        auto run = [](PhysicsWorld& pw, CollisionWorld& w, double seconds) {
            // Each body's triangles were added in world coordinates.
            for (double t = 0; t < seconds; t += 1.0 / 60)
                pw.step(1.0 / 60, w, [&](int b) {
                    for (int c : pw.collisionBodies(b)) w.setBodyTransform(c, pw.transform(b));
                });
        };
        auto lowest = [](const CollisionWorld& w, int c) {
            Vec3 mn, mx;
            w.bodyBounds(c, mn, mx);
            return mn;
        };
        {
            // It falls by the book, lands flat on the ground and comes to rest.
            CollisionWorld w;
            w.build();
            PhysicsWorld pw;
            const int b = addCube(pw, w, Vec3(0, 0, 20), 1);
            run(pw, w, 1.0);
            CHECK(near(lowest(w, 0).z, 20 - 0.5 * 9.81, 0.2));
            run(pw, w, 3.0);
            CHECK(near(lowest(w, 0).z, 0, 0.02));
            run(pw, w, 2.0);
            CHECK(pw.asleep(b));
            const Mat4 xf = pw.transform(b);
            CHECK(near(xf.at(0, 0), 1, 0.01) && near(xf.at(2, 2), 1, 0.01)); // not tipped over
            CHECK(near(lowest(w, 0).x, 0, 0.05));
            // Pushed, it wakes up and moves on the ground.
            pw.applyImpulse(b, Vec3(40, 0, 0), pw.centre(b));
            CHECK(!pw.asleep(b));
            run(pw, w, 0.3);
            CHECK(lowest(w, 0).x > 0.1);
            CHECK(near(lowest(w, 0).z, 0, 0.1));
        }
        auto slope = [](CollisionWorld& w, double degrees) {
            const double a = degrees * kPi / 180, L = 40;
            const Vec3 d(std::cos(a) * L, 0, -std::sin(a) * L);
            const Vec3 o(-5, -5, std::sin(a) * L + 2), s(0, 10, 0);
            w.addTriangle(o, o + d, o + d + s);
            w.addTriangle(o, o + d + s, o + s);
            w.build();
        };
        {
            // Steep and slippery: it slides down.
            CollisionWorld w;
            slope(w, 25);
            PhysicsWorld pw;
            PhysicsParams slick;
            slick.friction = 0.1;
            addCube(pw, w, Vec3(0, -0.5, 18), 1, slick);
            run(pw, w, 1.0); // lands
            const double v1 = pw.velocity(0).length();
            run(pw, w, 2.0);
            const double v3 = pw.velocity(0).length();
            // g (sin a - mu cos a) along the slope.
            const double expected = 9.81 * (std::sin(25 * kPi / 180) - 0.1 * std::cos(25 * kPi / 180));
            CHECK(near((v3 - v1) / 2, expected, 0.1));
            const double slid = lowest(w, 0).x;
            CHECK(slid > 3.0);
            CHECK(std::fabs(lowest(w, 0).y + 0.5) < 0.5); // straight down the slope
        }
        {
            // Same slope with grip: it stays where it lands.
            CollisionWorld w;
            slope(w, 25);
            PhysicsWorld pw;
            PhysicsParams grip;
            grip.friction = 0.9;
            // Set down gently: its base just above the slope where that is highest, at x = 0.
            addCube(pw, w, Vec3(0, -0.5, std::sin(25 * kPi / 180) * 40 + 2 - 5 * std::tan(25 * kPi / 180) + 0.03), 1, grip);
            run(pw, w, 2.5); // tips onto its base
            const double x1 = lowest(w, 0).x;
            CHECK(pw.transform(0).at(2, 2) > 0.85); // lying on its side's base, not rolled over
            run(pw, w, 3.0);
            CHECK(std::fabs(lowest(w, 0).x - x1) < 0.03);
            CHECK(pw.asleep(0));
        }
        {
            // Placed sunk into a floor by half its height, it comes out on top.
            CollisionWorld w;
            const Vec3 q[4] = {{-5, -5, 3}, {5, -5, 3}, {5, 5, 3}, {-5, 5, 3}};
            w.addTriangle(q[0], q[1], q[2]);
            w.addTriangle(q[0], q[2], q[3]);
            w.build();
            PhysicsWorld pw;
            addCube(pw, w, Vec3(0, 0, 2.6), 1); // centre above the floor by 0.1
            run(pw, w, 3.0);
            CHECK(near(lowest(w, 0).z, 3, 0.05));
        }
        {
            // It rests on a static block instead of falling through.
            CollisionWorld w;
            const Vec3 q[4] = {{-5, -5, 3}, {5, -5, 3}, {5, 5, 3}, {-5, 5, 3}};
            w.addTriangle(q[0], q[1], q[2]);
            w.addTriangle(q[0], q[2], q[3]);
            w.build();
            PhysicsWorld pw;
            addCube(pw, w, Vec3(0, 0, 6), 1);
            run(pw, w, 3.0);
            CHECK(near(lowest(w, 0).z, 3, 0.03));
        }
        {
            // A corner of the world poking at a flat side: the post test.
            CollisionWorld w;
            w.addTriangle(Vec3(0.4, 0.4, 2), Vec3(0.6, 0.4, 0), Vec3(0.4, 0.6, 0));
            w.build();
            PhysicsWorld pw;
            addCube(pw, w, Vec3(0, 0, 4), 1);
            run(pw, w, 0.8);
            CHECK(lowest(w, 0).z > 1.5); // stopped by the tip, or tilted off it, not through it at once
        }
        {
            // Mass: a heavy box shoves a light one aside; the other way round it hardly does.
            auto knock = [&](double hitter, double target) {
                CollisionWorld w;
                w.build();
                PhysicsWorld pw;
                PhysicsParams a, b;
                a.mass = hitter;
                b.mass = target;
                a.friction = b.friction = 0.05;
                a.bounce = b.bounce = 0;
                const int A = addCube(pw, w, Vec3(0, 0, 0), 1, a);
                addCube(pw, w, Vec3(1.5, 0, 0), 1, b);
                pw.applyImpulse(A, Vec3(hitter * 4, 0, 0), pw.centre(A));
                run(pw, w, 0.8);
                return lowest(w, 1).x - 1.5;
            };
            CHECK(knock(100, 5) > knock(5, 100) + 0.5);
        }
        {
            // A stack settles.
            CollisionWorld w;
            w.build();
            PhysicsWorld pw;
            addCube(pw, w, Vec3(0, 0, 0.5), 1);
            addCube(pw, w, Vec3(0, 0, 2), 1);
            run(pw, w, 4.0);
            CHECK(near(lowest(w, 0).z, 0, 0.05));
            CHECK(near(lowest(w, 1).z, 1, 0.08));
        }
    });

    test("names look in their own group first", [&] {
        auto entity = [](const char* name, std::vector<std::pair<int, std::string>> scope, int occ) {
            AnimEntity e;
            e.props.targetname = name;
            e.props.classname = "func_door";
            e.scope = std::move(scope);
            e.occurrence = occ;
            return e;
        };
        std::vector<AnimEntity> all;
        all.push_back(entity("button", {{1, "front"}}, 10));
        all.push_back(entity("door", {{1, "front"}}, 11));
        all.push_back(entity("button", {{2, "back"}}, 12));
        all.push_back(entity("door", {{2, "back"}}, 13));
        all.push_back(entity("master", {}, 14));
        all.push_back(entity("lamp", {}, 15));
        using V = std::vector<int>;
        CHECK(resolveEntityName(all, 0, "door") == V{1});
        CHECK(resolveEntityName(all, 2, "door") == V{3});
        CHECK((resolveEntityName(all, 4, "door") == V{1, 3})); // from outside: all of them
        CHECK(resolveEntityName(all, 4, "front/door") == V{1});
        CHECK(resolveEntityName(all, 0, "back/door") == V{3}); // reaching across
        CHECK(resolveEntityName(all, 0, "lamp") == V{5});      // not in the group: further out
        CHECK(resolveEntityName(all, 0, "nothing").empty());
        CHECK(resolveEntityName(all, 0, "").empty());
        CHECK(resolveEntityName(all, -1, "front/door") == V{1});
    });

    test("effects: voxelate", [&] {
        {
            // A box that fits the grid keeps its exact size, 4 x 4 x 4 cubes.
            Mesh m;
            cube(m);
            Material none;
            EffectResult r;
            VoxelateParams p;
            p.size = 0.25;
            CHECK(effectVoxelate(m, allFaces(m), p, &r));
            CHECK_EQ(m.aliveFaceCount(), 6 * 16);
            CHECK_EQ((int)r.faces.size(), m.aliveFaceCount());
            CHECK(!r.limited);
            CHECK(isSolid(m));
            CHECK(near(solidVolume(m), 1.0));
            Vec3 mn, mx;
            bool any = false;
            m.bounds(mn, mx, any);
            CHECK(mn.nearlyEquals(Vec3(0, 0, 0), 1e-9) && mx.nearlyEquals(Vec3(1, 1, 1), 1e-9));
            CHECK(m.aliveVertexCount() == 5 * 5 * 5 - 3 * 3 * 3);
            for (Id f = 0; f < (Id)m.faces.size(); ++f) // normals look out
                if (m.faces[f].alive) CHECK((m.faceInteriorPoint(f) - Vec3(0.5, 0.5, 0.5)).dot(m.faces[f].normal) > 0);
        }
        {
            // Merged, it is a plain box again.
            Mesh m;
            cube(m);
            VoxelateParams p;
            p.size = 0.25;
            p.mergeFlat = true;
            CHECK(effectVoxelate(m, allFaces(m), p));
            CHECK_EQ(m.aliveFaceCount(), 6);
            CHECK(near(solidVolume(m), 1.0));
        }
        {
            // Not filled: a shell, with an inner surface too.
            Mesh m;
            cube(m);
            VoxelateParams p;
            p.size = 0.25;
            p.fill = false;
            CHECK(effectVoxelate(m, allFaces(m), p));
            CHECK_EQ(m.aliveFaceCount(), 6 * 16 + 6 * 4);
            CHECK(near(solidVolume(m), 1.0 - 0.125, 1e-6));
        }
        {
            // A size that does not fit rounds up to whole cubes that cover it.
            Mesh m;
            cube(m);
            VoxelateParams p;
            p.size = 0.3;
            CHECK(effectVoxelate(m, allFaces(m), p));
            CHECK(near(solidVolume(m), 1.2 * 1.2 * 1.2, 1e-6));
        }
        {
            // A flat face is one layer thick, and open shapes do not fill.
            Mesh m;
            m.drawPolyline({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, true);
            VoxelateParams p;
            p.size = 0.25;
            CHECK(effectVoxelate(m, allFaces(m), p));
            CHECK(near(solidVolume(m), 0.25, 1e-6));
            Vec3 mn, mx;
            bool any = false;
            m.bounds(mn, mx, any);
            CHECK(near(mx.z - mn.z, 0.25));
        }
        {
            // A slanted surface becomes stairs of cubes.
            Mesh m;
            m.drawPolyline({{0, 0, 0}, {4, 0, 2}, {4, 4, 2}, {0, 4, 0}}, true);
            VoxelateParams p;
            p.size = 0.5;
            CHECK(effectVoxelate(m, allFaces(m), p));
            CHECK(m.aliveFaceCount() > 40);
            for (Id f = 0; f < (Id)m.faces.size(); ++f) // on the grid, along the axes
                if (m.faces[f].alive) CHECK(near(std::fabs(m.faces[f].normal.x) + std::fabs(m.faces[f].normal.y) + std::fabs(m.faces[f].normal.z), 1));
        }
        {
            // Materials stay; each side takes the source facing its way.
            Mesh m;
            cube(m);
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive) m.faces[f].front.material = m.faces[f].normal.z > 0.5 ? 3 : 1;
            VoxelateParams p;
            p.size = 0.25;
            CHECK(effectVoxelate(m, allFaces(m), p));
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive) CHECK_EQ(m.faces[f].front.material, m.faces[f].normal.z > 0.5 ? 3 : 1);
        }
        {
            // Asking too much makes bigger cubes, and says so; bad input changes nothing.
            Mesh m;
            cube(m, 100);
            EffectResult r;
            VoxelateParams p;
            p.size = 0.01;
            CHECK(effectVoxelate(m, allFaces(m), p, &r));
            CHECK(r.limited);
            CHECK(m.aliveFaceCount() <= kEffectTriangleLimit);
            Mesh same;
            cube(same);
            p.size = 0;
            std::string err;
            CHECK(!effectVoxelate(same, allFaces(same), p, nullptr, &err) && !err.empty());
            CHECK_EQ(same.aliveFaceCount(), 6);
            p.size = 0.1;
            CHECK(!effectVoxelate(same, {}, p, nullptr, &err));
        }
        {
            // Only what is selected changes.
            Mesh m;
            cube(m);
            m.drawPolyline({{5, 0, 0}, {6, 0, 0}, {6, 1, 0}, {5, 1, 0}}, true);
            std::set<Id> box;
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && m.faceInteriorPoint(f).x < 2) box.insert(f);
            VoxelateParams p;
            p.size = 0.5;
            CHECK(effectVoxelate(m, box, p));
            CHECK_EQ(m.aliveFaceCount(), 6 * 4 + 1);
        }
    });

    test("primitives: closed, outward, on the ground", [&] {
        auto softCount = [](const Mesh& m) {
            int n = 0;
            for (const Edge& e : m.edges) n += e.alive && e.soft;
            return n;
        };
        auto check = [&](PrimitiveParams p, int verts, int edges, int faces, double volume, double volTol) {
            Mesh m;
            std::string err;
            CHECK(buildPrimitive(p, m, &err));
            if (!err.empty()) std::printf("  %s: %s\n", primitiveName(p.kind), err.c_str());
            CHECK_EQ(m.aliveVertexCount(), verts);
            CHECK_EQ(m.aliveEdgeCount(), edges);
            CHECK_EQ(m.aliveFaceCount(), faces);
            std::string why;
            const bool solid = isSolid(m, &why);
            CHECK(solid);
            if (!solid) std::printf("  %s: %s\n", primitiveName(p.kind), why.c_str());
            // Positive volume means the faces point outwards.
            const double v = solidVolume(m);
            CHECK(std::fabs(v - volume) <= volume * volTol);
            if (std::fabs(v - volume) > volume * volTol) std::printf("  %s volume %g, expected %g\n", primitiveName(p.kind), v, volume);
            Vec3 mn, mx;
            bool any = false;
            m.bounds(mn, mx, any);
            CHECK(std::fabs(mn.z) < 1e-9);
            CHECK(std::fabs(mn.x + mx.x) < 1e-6 && std::fabs(mn.y + mx.y) < 1e-6);
            return m;
        };
        const double r = 1;
        PrimitiveParams p;
        p.radius = r;
        p.kind = PrimitiveKind::Tetrahedron;
        check(p, 4, 6, 4, 8 * std::sqrt(3.0) / 27, 1e-6);
        p.kind = PrimitiveKind::Octahedron;
        check(p, 6, 12, 8, 4.0 / 3, 1e-6);
        p.kind = PrimitiveKind::Dodecahedron;
        {
            Mesh m = check(p, 20, 30, 12, 2.785163863, 1e-6);
            int pentagons = 0;
            for (const Face& f : m.faces) pentagons += f.alive && f.outer.size() == 5;
            CHECK_EQ(pentagons, 12);
            CHECK_EQ(softCount(m), 0);
            // It rests on a face: five vertices on the ground.
            int low = 0;
            for (const Vertex& v : m.vertices) low += std::fabs(v.p.z) < 1e-9;
            CHECK_EQ(low, 5);
        }
        p.kind = PrimitiveKind::Icosahedron;
        check(p, 12, 30, 20, 2.536150994, 1e-6);
        p.kind = PrimitiveKind::Box;
        p.width = 2; p.depth = 3; p.height = 4;
        check(p, 8, 12, 6, 24, 1e-9);
        p.kind = PrimitiveKind::Sphere;
        p.segments = 24; p.rings = 12;
        {
            Mesh m = check(p, 24 * 11 + 2, 24 * 11 + 24 * 12, 24 * 12, 4.0 / 3 * kPi, 0.05);
            CHECK_EQ(softCount(m), m.aliveEdgeCount());
            CHECK(std::fabs(m.vertices[0].p.z) < 2 * r + 1e-9);
        }
        p.kind = PrimitiveKind::GeoSphere;
        p.frequency = 3;
        check(p, 10 * 9 + 2, 30 * 9, 20 * 9, 4.0 / 3 * kPi, 0.08);
        p.kind = PrimitiveKind::Cylinder;
        p.height = 2; p.segments = 16;
        {
            Mesh m = check(p, 32, 48, 18, kPi * 2, 0.03);
            CHECK_EQ(softCount(m), 16); // the vertical edges; the rims stay hard
            std::set<Id> curves;
            for (const Edge& e : m.edges)
                if (e.curve != kNone) curves.insert(e.curve);
            CHECK_EQ((int)curves.size(), 2);
        }
        p.kind = PrimitiveKind::Cone;
        p.radius2 = 0;
        check(p, 17, 32, 17, kPi * 2 / 3, 0.03);
        p.radius2 = 0.5; // frustum
        check(p, 32, 48, 18, kPi * 2 / 3 * (1 + 0.5 + 0.25), 0.03);
        p.kind = PrimitiveKind::Torus;
        p.radius = 2; p.radius2 = 0.5; p.segments = 32; p.rings = 16;
        check(p, 32 * 16, 2 * 32 * 16, 32 * 16, 2 * kPi * kPi * 2 * 0.25, 0.05);

        Mesh bad;
        std::string err;
        p.radius2 = 3; // tube wider than the ring
        CHECK(!buildPrimitive(p, bad, &err) && !err.empty());
        p.kind = PrimitiveKind::Sphere;
        p.radius = 0;
        CHECK(!buildPrimitive(p, bad, &err));
        p.radius = 1; p.smooth = false;
        Mesh hard;
        CHECK(buildPrimitive(p, hard));
        CHECK_EQ(softCount(hard), 0);
    });

    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);


    test("timeline: tweens, holds, turns without shrinking", [&] {
        ModelState st;
        st.defs.push_back(ComponentDef{});
        Instance in;
        in.def = 0;
        st.instances.push_back(in);
        SceneObject lamp;
        lamp.intensity = 1;
        st.objects.push_back(lamp);
        TimelineLayer box;
        box.kind = TimelineLayer::Instance;
        box.target = 0;
        setKey(box, captureKey(st, box, 1));
        st.instances[0].xf = Mat4::translation(Vec3(10, 0, 0)) * Mat4::rotation(Vec3(0, 0, 1), kPi / 2);
        setKey(box, captureKey(st, box, 11));
        CHECK(box.keys.size() == 2 && box.keys[0].frame == 1 && box.keys[1].frame == 11);
        st.timeline.layers.push_back(box);
        TimelineLayer light;
        light.kind = TimelineLayer::Object;
        light.target = 0;
        setKey(light, captureKey(st, light, 1, false)); // holds: no tween
        st.objects[0].intensity = 5;
        setKey(light, captureKey(st, light, 11));
        st.timeline.layers.push_back(light);
        CHECK(applyTimeline(st, 6));
        const Mat4& m = st.instances[0].xf;
        CHECK(std::fabs(m.at(0, 3) - 5) < 1e-9);
        // Half way round a quarter turn: 45°, and the axes keep their length.
        const Vec3 xAxis(m.at(0, 0), m.at(1, 0), m.at(2, 0));
        CHECK(std::fabs(xAxis.length() - 1) < 1e-9);
        CHECK(std::fabs(std::atan2(xAxis.y, xAxis.x) - kPi / 4) < 1e-9);
        CHECK(std::fabs(st.objects[0].intensity - 1) < 1e-12); // held
        applyTimeline(st, 11);
        CHECK(std::fabs(st.objects[0].intensity - 5) < 1e-12);
        applyTimeline(st, 50); // after the last key: stays there
        CHECK(std::fabs(st.instances[0].xf.at(0, 3) - 10) < 1e-9);
        CHECK(!applyTimeline(st, 50)); // nothing more to move
        CHECK_EQ(st.timeline.lastKeyFrame(), 11);
        // A scaled one blends its scale.
        const Mat4 big = Mat4::scale(Vec3(3, 3, 3));
        const Mat4 half = interpolateTransform(Mat4(), big, 0.5);
        CHECK(std::fabs(half.at(0, 0) - 2) < 1e-9 && std::fabs(half.at(2, 2) - 2) < 1e-9);
    });


    // ---- De-triangulate, Hollow, Solidify ------------------------------------
    {
        auto allFaces = [](const Mesh& m) {
            std::set<Id> f;
            for (Id i = 0; i < (Id)m.faces.size(); ++i)
                if (m.faces[i].alive) f.insert(i);
            return f;
        };
        // A box of 12 triangles, as an STL brings it (slightly off, like floats).
        auto triBox = [](Mesh& m, Vec3 lo, Vec3 hi, bool inward = false) {
            Vec3 c[8];
            for (int i = 0; i < 8; ++i) c[i] = Vec3((i & 1) ? hi.x : lo.x, (i & 2) ? hi.y : lo.y, (i & 4) ? hi.z : lo.z);
            const int q[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
            int n = 0;
            for (const auto& f : q) {
                Id v[4];
                for (int k = 0; k < 4; ++k) v[k] = m.addVertex(c[f[k]] + Vec3(1e-9 * ((n * 7 + k) % 3), 0, 0));
                ++n;
                const Vec3 out = (c[f[0]] + c[f[2]]) * 0.5 - (lo + hi) * 0.5;
                for (auto t : {std::array<Id, 3>{v[0], v[1], v[2]}, std::array<Id, 3>{v[0], v[2], v[3]}})
                    m.addFaceRaw({t[0], t[1], t[2]}, {}, inward ? -out : out);
            }
        };
        test("effects: de-triangulate joins an STL box into six faces", [&] {
            Mesh m;
            triBox(m, Vec3(0, 0, 0), Vec3(2, 1, 0.5));
            CHECK_EQ(m.aliveFaceCount(), 12);
            std::string err;
            CHECK(effectDetriangulate(m, allFaces(m), DetriangulateParams{}, nullptr, &err));
            CHECK_EQ(m.aliveFaceCount(), 6);
            CHECK_EQ(m.aliveEdgeCount(), 12);
            CHECK(isSolid(m) && std::fabs(solidVolume(m) - 1.0) < 1e-6);
        });
        test("effects: de-triangulate makes quads on a curved surface", [&] {
            PrimitiveParams pp;
            pp.kind = PrimitiveKind::Cylinder;
            pp.segments = 16;
            Mesh m;
            CHECK(buildPrimitive(pp, m));
            const double v0 = solidVolume(m);
            CHECK(effectTriangulate(m, allFaces(m)));
            const int tris = m.aliveFaceCount();
            DetriangulateParams dp;
            dp.quads = true;
            CHECK(effectDetriangulate(m, allFaces(m), dp));
            // Two caps and 16 side quads.
            CHECK(m.aliveFaceCount() < tris && m.aliveFaceCount() == 18);
            CHECK(isSolid(m) && std::fabs(solidVolume(m) - v0) < 1e-9);
        });
        test("effects: hollow a box: an inner wall facing the cavity", [&] {
            Mesh m;
            rect(m, 0, 0, 1, 1);
            m.pushPull(onlyFace(m), m.faces[onlyFace(m)].normal.z < 0 ? -1 : 1);
            HollowParams hp;
            hp.thickness = 0.1;
            hp.detail = 40;
            EffectResult r;
            std::string err;
            CHECK(effectHollow(m, allFaces(m), hp, &r, &err));
            // Outer shell plus inner shell, each closed; the material left is the
            // 1 m cube minus the 0.8 m cavity.
            CHECK(isSolid(m));
            const double v = solidVolume(m), want = 1.0 - 0.8 * 0.8 * 0.8;
            std::printf("    hollow box volume %.4f (want %.4f), %d faces\n", v, want, m.aliveFaceCount());
            CHECK(std::fabs(v - want) < 0.02);
            // The inner wall's flat sides became n-gons, not thousands of triangles.
            CHECK(m.aliveFaceCount() < 200);
            // Thicker than half the box: nothing to hollow.
            Mesh b;
            rect(b, 0, 0, 1, 1);
            b.pushPull(onlyFace(b), b.faces[onlyFace(b)].normal.z < 0 ? -1 : 1);
            hp.thickness = 0.6;
            CHECK(!effectHollow(b, allFaces(b), hp, nullptr, &err) && !err.empty());
            // An open surface is refused.
            Mesh plane;
            rect(plane, 0, 0, 1, 1);
            hp.thickness = 0.1;
            CHECK(!effectHollow(plane, allFaces(plane), hp, nullptr, &err));
        });
        test("effects: hollow a torus (a shape with a hole through it)", [&] {
            PrimitiveParams pp;
            pp.kind = PrimitiveKind::Torus;
            pp.radius = 1;
            pp.radius2 = 0.4;
            pp.segments = 24;
            pp.rings = 12;
            Mesh m;
            CHECK(buildPrimitive(pp, m));
            const double v0 = solidVolume(m);
            HollowParams hp;
            hp.thickness = 0.1;
            hp.detail = 60;
            std::string err;
            CHECK(effectHollow(m, allFaces(m), hp, nullptr, &err));
            CHECK(isSolid(m));
            const double v = solidVolume(m);
            std::printf("    torus %.4f -> hollow %.4f\n", v0, v);
            // Roughly a tube wall: 1 - (0.3/0.4)^2 of the volume.
            CHECK(v > 0 && std::fabs(v / v0 - (1 - 0.5625)) < 0.06);
        });
        // A sphere cut at its equator: the dome above (open at the bottom).
        auto dome = [&](Mesh& m, double r) {
            PrimitiveParams pp;
            pp.kind = PrimitiveKind::Sphere;
            pp.radius = r;
            pp.segments = 24;
            pp.rings = 12;
            CHECK(buildPrimitive(pp, m));
            for (Id f : allFaces(m)) {
                Vec3 c;
                for (Id v : m.faces[f].outer) c += m.pos(v);
                if (c.z / m.faces[f].outer.size() < r) m.eraseFace(f);
            }
            m.removeOrphanVertices();
        };
        // Each face not in `before` and not lying on the plane z = rimZ is
        // a parallel copy of one of `before`, `t` away on the side `side`.
        auto copiesExact = [](const Mesh& m, const std::vector<Plane>& before, const std::set<Id>& old, double t, double side, double rimZ) {
            int copies = 0;
            for (Id f = 0; f < (Id)m.faces.size(); ++f) {
                if (!m.faces[f].alive || old.count(f)) continue;
                bool onRim = true;
                for (Id v : m.faceVertices(f)) onRim = onRim && std::fabs(m.pos(v).z - rimZ) < 1e-9;
                if (onRim) continue;
                bool found = false;
                for (const Plane& P : before) {
                    if (m.faces[f].normal.dot(P.n) * side < 1 - 1e-9) continue;
                    bool all = true;
                    for (Id v : m.faceVertices(f)) all = all && std::fabs(P.distance(m.pos(v)) - side * t) < 1e-9;
                    if (all) { found = true; break; }
                }
                if (!found) return -1;
                ++copies;
            }
            return copies;
        };
        test("effects: thicken a dome inward: a bowl with exact walls and a flat rim", [&] {
            Mesh m;
            const double R = 0.5, t = 0.05;
            dome(m, R);
            const std::set<Id> old = allFaces(m);
            std::vector<Plane> planes;
            for (Id f : old) planes.push_back(m.facePlane(f));
            ThickenParams tp;
            tp.thickness = t;
            EffectResult r;
            std::string err;
            CHECK(effectThicken(m, old, tp, &r, &err));
            CHECK(err.empty());
            CHECK(isSolid(m));
            CHECK_EQ(copiesExact(m, planes, old, t, -1, R), (int)old.size());
            // One flat ring at the equator, facing down.
            int ring = 0;
            for (Id f : allFaces(m)) {
                bool onRim = true;
                for (Id v : m.faceVertices(f)) onRim = onRim && std::fabs(m.pos(v).z - R) < 1e-9;
                if (onRim) {
                    ++ring;
                    CHECK(m.faces[f].normal.z < -0.999 && m.faces[f].holes.size() == 1);
                }
            }
            CHECK_EQ(ring, 1);
            const double v = solidVolume(m), want = 2.0 / 3 * kPi * (R * R * R - (R - t) * (R - t) * (R - t));
            std::printf("    bowl volume %.6f (smooth dome %.6f), %d faces\n", v, want, m.aliveFaceCount());
            CHECK(v > 0 && std::fabs(v / want - 1) < 0.05);
            CHECK_EQ((int)r.faces.size(), m.aliveFaceCount());
        });
        test("effects: thicken a dome outward", [&] {
            Mesh m;
            const double R = 0.5, t = 0.02;
            dome(m, R);
            const std::set<Id> old = allFaces(m);
            std::vector<Plane> planes;
            for (Id f : old) planes.push_back(m.facePlane(f));
            ThickenParams tp;
            tp.thickness = t;
            tp.outward = true;
            std::string err;
            CHECK(effectThicken(m, old, tp, nullptr, &err));
            CHECK(isSolid(m));
            CHECK_EQ(copiesExact(m, planes, old, t, 1, R), (int)old.size());
            // The dome itself now faces the hollow under it.
            for (Id f : old) {
                const Vec3 c = m.faceInteriorPoint(f) - Vec3(0, 0, R);
                CHECK(m.faces[f].normal.dot(c) < 0);
            }
            const double v = solidVolume(m), want = 2.0 / 3 * kPi * ((R + t) * (R + t) * (R + t) - R * R * R);
            CHECK(std::fabs(v / want - 1) < 0.05);
        });
        test("effects: thicken a sheet and a box: exact volumes", [&] {
            for (bool outward : {false, true}) {
                Mesh m;
                rect(m, 0, 0, 2, 1);
                ThickenParams tp;
                tp.thickness = 0.1;
                tp.outward = outward;
                CHECK(effectThicken(m, allFaces(m), tp));
                CHECK(isSolid(m));
                CHECK(std::fabs(solidVolume(m) - 0.2) < 1e-9);
                CHECK_EQ(m.aliveFaceCount(), 6);
            }
            Mesh b;
            rect(b, 0, 0, 1, 1);
            b.pushPull(onlyFace(b), b.faces[onlyFace(b)].normal.z < 0 ? -1 : 1);
            ThickenParams tp;
            tp.thickness = 0.1;
            CHECK(effectThicken(b, allFaces(b), tp));
            CHECK(isSolid(b) && std::fabs(solidVolume(b) - (1 - 0.8 * 0.8 * 0.8)) < 1e-9);
            CHECK_EQ(b.aliveFaceCount(), 12);
            // An open box (no lid): walls inward, the rim flat on top.
            Mesh o;
            rect(o, 0, 0, 1, 1);
            o.pushPull(onlyFace(o), o.faces[onlyFace(o)].normal.z < 0 ? -1 : 1);
            for (Id f : allFaces(o))
                if (o.faces[f].normal.z > 0.9) o.eraseFace(f);
            CHECK(effectThicken(o, allFaces(o), tp));
            CHECK(isSolid(o) && std::fabs(solidVolume(o) - (1 - 0.8 * 0.8 * 0.9)) < 1e-9);
        });
        test("effects: thicken a wavy surface of warped quads (sculpted or imported)", [&] {
            Mesh w;
            const int n = 12;
            std::vector<std::vector<Id>> v(n + 1, std::vector<Id>(n + 1));
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= n; ++j)
                    v[i][j] = w.addVertexRaw(Vec3(i * 0.01, j * 0.01, 0.003 * std::sin(i * 0.9) * std::cos(j * 0.7) + 0.0004 * ((i * 7 + j * 3) % 5)));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) w.addFaceRaw({v[i][j], v[i + 1][j], v[i + 1][j + 1], v[i][j + 1]}, {}, Vec3(0, 0, 1));
            for (bool outward : {false, true}) {
                Mesh m = w;
                ThickenParams tp;
                tp.thickness = 0.001;
                tp.outward = outward;
                std::string err;
                CHECK(effectThicken(m, allFaces(m), tp, nullptr, &err));
                CHECK(isSolid(m));
                // About area x thickness, and mostly quads like the original
                // (pieces of the rim of a warped surface may be triangles).
                CHECK(std::fabs(solidVolume(m) / (0.12 * 0.12 * 0.001) - 1) < 0.08);
                int quads = 0;
                for (Id f : allFaces(m)) quads += m.faces[f].outer.size() == 4;
                CHECK(quads > m.aliveFaceCount() * 0.7);
            }
        });
        test("effects: thicken turns mixed-up faces one way; refuses what it cannot do", [&] {
            // A dome with every other face turned around.
            Mesh m;
            dome(m, 0.5);
            int k = 0;
            for (Id f : allFaces(m))
                if (k++ % 2) m.reverseFace(f);
            ThickenParams tp;
            tp.thickness = 0.03;
            std::string err;
            CHECK(effectThicken(m, allFaces(m), tp, nullptr, &err));
            CHECK(isSolid(m));
            // Thicker than the dome is round: refused, nothing changed.
            Mesh d;
            dome(d, 0.5);
            const int n0 = d.aliveFaceCount();
            tp.thickness = 0.7;
            CHECK(!effectThicken(d, allFaces(d), tp, nullptr, &err) && !err.empty());
            CHECK_EQ(d.aliveFaceCount(), n0);
            // Three faces on one edge.
            Mesh t3;
            const Id a = t3.addVertex(Vec3(0, 0, 0)), b = t3.addVertex(Vec3(1, 0, 0));
            t3.addFaceRaw({a, b, t3.addVertex(Vec3(0.5, 1, 0))}, {});
            t3.addFaceRaw({a, b, t3.addVertex(Vec3(0.5, -1, 0))}, {});
            t3.addFaceRaw({a, b, t3.addVertex(Vec3(0.5, 0, 1))}, {});
            tp.thickness = 0.01;
            CHECK(!effectThicken(t3, allFaces(t3), tp, nullptr, &err));
        });
        test("effects: solidify removes inner walls, sealed hollows and loose sheets", [&] {
            Mesh m;
            triBox(m, Vec3(0, 0, 0), Vec3(2, 2, 2));
            triBox(m, Vec3(0.5, 0.5, 0.5), Vec3(1.5, 1.5, 1.5), true); // a sealed hollow
            // A wall inside the solid and a sheet sticking out of it.
            m.drawPolyline({{1, 0.2, 0.2}, {1, 0.4, 0.2}, {1, 0.4, 0.4}, {1, 0.2, 0.4}}, true);
            m.drawPolyline({{3, 0, 0}, {4, 0, 0}, {4, 1, 0}, {3, 1, 0}}, true);
            std::string err;
            CHECK(effectSolidify(m, allFaces(m), SolidifyParams{}, nullptr, &err));
            CHECK_EQ(m.aliveFaceCount(), 12); // just the outer box
            CHECK(isSolid(m) && std::fabs(solidVolume(m) - 8) < 1e-6);
        });
        test("effects: solidify merges overlapping parts and turns faces the right way", [&] {
            Mesh m;
            rect(m, 0, 0, 2, 2);
            m.pushPull(onlyFace(m), m.faces[onlyFace(m)].normal.z < 0 ? -2 : 2);
            Mesh b;
            rect(b, 1, 1, 3, 3);
            b.pushPull(onlyFace(b), b.faces[onlyFace(b)].normal.z < 0 ? -2 : 2);
            for (Id f = 0; f < (Id)b.faces.size(); ++f)
                if (b.faces[f].alive && b.faces[f].normal.x > 0.9) b.reverseFace(f); // one face inside out
            appendMesh(m, b, Mat4::translation(Vec3(0, 0, 1)));
            std::string err;
            CHECK(effectSolidify(m, allFaces(m), SolidifyParams{}, nullptr, &err));
            CHECK(isSolid(m));
            const double v = solidVolume(m);
            std::printf("    union volume %.4f (want 15)\n", v);
            CHECK(std::fabs(v - 15) < 1e-6); // 8 + 8 - the 1 m overlap
        });
        test("effects: solidify fills a missing side and removes a fin, every other face kept", [&] {
            Mesh m;
            triBox(m, Vec3(0, 0, 0), Vec3(2, 2, 2));
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && m.faces[f].normal.z > 0.9) m.eraseFace(f);   // (no lid)
            m.touch();
            const Id a = m.findVertex(Vec3(2, 0, 0)), b = m.findVertex(Vec3(2, 0, 2));
            m.addFaceRaw({a, b, m.addVertexRaw(Vec3(3, -1, 1))}, {});   // (a third face on an edge)
            EffectResult r;
            std::string err;
            CHECK(effectSolidify(m, allFaces(m), SolidifyParams{}, &r, &err));
            CHECK(isSolid(m) && std::fabs(solidVolume(m) - 8) < 1e-6 && m.aliveFaceCount() == 11);
            CHECK(r.note.rfind("repaired", 0) == 0 && r.faces.size() == 11);
            for (Id f : r.faces) CHECK(m.faces[f].normal.dot(m.faceInteriorPoint(f) - Vec3(1, 1, 1)) > 0);
        });
        test("effects: solidify wraps what can't be repaired in a closed skin, tight and sharp", [&] {
            // A box and a ball of triangles that don't meet: each drawn in a little towards its middle.
            Mesh whole, m;
            triBox(whole, Vec3(0, 0, 0), Vec3(2, 1, 1));
            effectSubdivide(whole, allFaces(whole), 12);
            PrimitiveParams sp;
            sp.kind = PrimitiveKind::Sphere, sp.radius = 0.4, sp.segments = 64, sp.rings = 32;
            Mesh ball;
            buildPrimitive(sp, ball);
            appendMesh(whole, ball, Mat4::translation(Vec3(1, 0.5, 0.8)));   // (it stands on its lowest point)
            for (Id f = 0; f < (Id)whole.faces.size(); ++f) {
                if (!whole.faces[f].alive) continue;
                std::vector<Id> loop;
                const Vec3 c = whole.faceInteriorPoint(f);
                for (Id v : whole.faces[f].outer) loop.push_back(m.addVertexRaw(whole.pos(v) + (c - whole.pos(v)) * 0.04));
                const Id g = m.addFaceRaw(loop, {}, whole.faces[f].normal);
                m.faces[g].front.material = c.z > 1.0001 ? 1 : 0;
            }
            m.touch();
            CHECK(!isSolid(m));
            EffectResult r;
            std::string err;
            Mesh s = m;
            SolidifyParams p;
            CHECK(effectSolidify(s, allFaces(s), p, &r, &err) && isSolid(s) && r.note.find("skin") != std::string::npos);
            // the box, and the ball's part over it (a cap 0.6 high)
            const double want = 2 + kPi * 0.36 * (1.2 - 0.6) / 3, v = solidVolume(s);
            std::printf("    wrapped: %d faces to %d, volume %.4f (want %.4f)\n", m.aliveFaceCount(), s.aliveFaceCount(), want, v);
            CHECK(std::fabs(v - want) < want * 0.01 && s.aliveFaceCount() < m.aliveFaceCount());
            Vec3 mn, mx;
            bool any;
            s.bounds(mn, mx, any);
            CHECK((mn - Vec3(0, 0, 0)).length() < 0.006 && std::fabs(mx.x - 2) < 0.004 && std::fabs(mx.y - 1) < 0.004);   // (corners sharp: a cell is 16 mm)
            bool top = true;
            for (Id f : r.faces) {
                const Vec3 c = s.faceInteriorPoint(f);
                if (c.z > 1.1) top = top && s.faces[f].front.material == 1;
                if (c.z < 0.9) top = top && s.faces[f].front.material == 0;
            }
            CHECK(top);   // (each part keeps its material)
            // the same again, the same to the last number
            Mesh s2 = m;
            CHECK(effectSolidify(s2, allFaces(s2), p, nullptr, &err) && s2.vertices.size() == s.vertices.size() && s2.faces.size() == s.faces.size());
            // asked for: the hull
            p.method = SolidifyParams::Convex;
            Mesh h = m;
            CHECK(effectSolidify(h, allFaces(h), p, &r, &err) && isSolid(h) && solidVolume(h) > v && solidVolume(h) < 2 * 1 * 1.61);
            // repair only: as it is told
            p.method = SolidifyParams::Repair;
            Mesh k = m;
            effectSolidify(k, allFaces(k), p, nullptr, &err);
            CHECK(!isSolid(k));
        });
        test("effects: solidify makes a solid of anything: random triangles, cells that touch at corners, a sheet", [&] {
            uint32_t seed = 1;
            auto rnd = [&] { return double((seed = seed * 1664525u + 1013904223u) >> 8) / double(1u << 24); };
            for (int round = 0; round < 8; ++round) {
                Mesh m;
                for (int i = 0; i < 20 + round * 60; ++i) {
                    const Vec3 c(rnd(), rnd(), rnd());
                    std::vector<Id> loop;
                    for (int k = 0; k < 3; ++k) loop.push_back(m.addVertexRaw(c + Vec3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5) * (round % 2 ? 0.3 : 1.2)));
                    m.addFaceRaw(loop, {});
                }
                m.touch();
                std::string err;
                SolidifyParams p;
                p.detail = 64;
                p.method = round < 4 ? SolidifyParams::Automatic : SolidifyParams::Wrap;
                CHECK(effectSolidify(m, allFaces(m), p, nullptr, &err) && isSolid(m));
            }
            Mesh c;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < 4; ++k)
                        if ((i + j + k) % 2) triBox(c, Vec3(i, j, k), Vec3(i + 1, j + 1, k + 1));
            std::string err;
            SolidifyParams p;
            p.detail = 48, p.method = SolidifyParams::Wrap;
            CHECK(effectSolidify(c, allFaces(c), p, nullptr, &err) && isSolid(c));
            Mesh s;
            rect(s, 0, 0, 1, 1);
            p.method = SolidifyParams::Automatic;
            CHECK(effectSolidify(s, allFaces(s), p, nullptr, &err) && isSolid(s) && solidVolume(s) < 0.02);
            // faces joined to others that were not selected: those stay as they are, never cut off
            Mesh j;
            triBox(j, Vec3(0, 0, 0), Vec3(1, 1, 1));
            std::set<Id> one{*allFaces(j).begin()};
            p.method = SolidifyParams::Wrap;
            CHECK(!effectSolidify(j, one, p, nullptr, &err) && j.aliveFaceCount() == 12 && isSolid(j));
        });
        test("effects: solidify closes small holes, keeps them closed, still drops small sheets", [&] {
            PrimitiveParams sp;
            sp.kind = PrimitiveKind::Sphere;
            sp.radius = 0.5;
            sp.segments = 96;
            sp.rings = 48;
            Mesh ball;
            buildPrimitive(sp, ball);
            const int n0 = ball.aliveFaceCount();
            SolidifyParams coarse; // holes up to 4 cells (12.5 cm) across get closed
            coarse.detail = 32;
            const double v0 = solidVolume(ball);
            // A flat hole (one quad gone) and a bent one (two quads side by
            // side: their outline is not in a plane).
            std::vector<Id> quads;
            for (Id f = 0; f < (Id)ball.faces.size(); ++f)
                if (ball.faces[f].alive && ball.faces[f].outer.size() == 4) quads.push_back(f);
            const Id lone = quads[quads.size() / 3];
            Id pairA = kNone, pairB = kNone;
            for (size_t i = quads.size() * 2 / 3; i < quads.size() && pairB == kNone; ++i)
                for (Id e : ball.faceEdges(quads[i]))
                    for (Id g : ball.edgeFaces(e))
                        if (g != quads[i] && ball.faces[g].outer.size() == 4 && pairB == kNone &&
                            std::fabs(ball.faces[g].normal.z - ball.faces[quads[i]].normal.z) > 1e-3)
                            pairA = quads[i], pairB = g;
            CHECK(pairB != kNone);
            for (Id f : {lone, pairA, pairB}) ball.eraseFace(f);
            ball.touch();
            CHECK(!isSolid(ball));
            Mesh m = ball;
            std::string err;
            CHECK(effectSolidify(m, allFaces(m), coarse, nullptr, &err));
            CHECK(isSolid(m));
            CHECK(std::fabs(solidVolume(m) - v0) < v0 * 1e-3);
            const int n1 = m.aliveFaceCount();
            CHECK(n1 >= n0 - 1); // the flat hole one face, the bent one triangles
            // Again: nothing more to do, nothing taken away.
            CHECK(effectSolidify(m, allFaces(m), coarse, nullptr, &err));
            CHECK(isSolid(m));
            CHECK_EQ(m.aliveFaceCount(), n1);
            // Off: the holes stay.
            Mesh k = ball;
            SolidifyParams keepOpen = coarse;
            keepOpen.closeHoles = false;
            effectSolidify(k, allFaces(k), keepOpen, nullptr, &err);
            CHECK(!isSolid(k));
            // A small loose sheet next to a solid is not "closed" into a
            // flat double face: it goes as before.
            Mesh s;
            triBox(s, Vec3(0, 0, 0), Vec3(2, 2, 2));
            s.drawPolyline({{3, 0, 0}, {3.05, 0, 0}, {3.05, 0.05, 0}, {3, 0.05, 0}}, true);
            CHECK(effectSolidify(s, allFaces(s), SolidifyParams{}, nullptr, &err));
            CHECK_EQ(s.aliveFaceCount(), 12);
            CHECK(isSolid(s));
        });
    }


    test("binary .forma: a mesh comes back exactly as it was, and damaged bytes are refused", [&] {
        Mesh m;
        m.drawPolyline({{0, 0, 0}, {4, 0, 0}, {4, 3, 0.1 + 0.2}, {0, 3, 0.1 + 0.2}}, true);
        rect(m, 10, 0, 14, 4);
        rect(m, 11, 1, 12, 2);   // (a hole, and a face in it)
        const Id curve = m.newCurveId();
        m.edges[1].soft = m.edges[1].smooth = true, m.edges[2].hidden = true, m.edges[3].curve = curve;
        m.vertices[2].paint = {{1, 0.25f, 1}, {3, 0.5f, 2.5f}};
        TexMap t;
        t.valid = t.shared = true;
        t.origin = Vec3(1.0 / 3, 2, 3), t.u = Vec3(0.7, 0, 0), t.v = Vec3(0, 1e-9, 0);
        for (Face& f : m.faces) f.front.material = 2, f.front.tex = t, f.back.axis = Vec3(0, 0, 1);
        m.faces[0].front.axis = Vec3(0, 0.6, 0.8), m.faces[0].back.axis = -m.faces[0].front.axis;
        m.faces[0].hidden = true;
        TexMap& bent = m.faces[0].back.tex;
        bent = t, bent.projected = true;
        for (Id v : m.faces[0].outer) bent.cornerPos.push_back(m.pos(v)), bent.cornerFix.emplace_back(0.01 * v, -0.5);
        bent.cornerLoops = {int(m.faces[0].outer.size())};
        m.addVertexRaw(Vec3(9, 9, 9));
        m.vertices.back().alive = false;   // (dead: not kept)
        const std::string bytes = packMesh(m);
        Mesh want = m, b;
        want.compact();
        std::vector<Id> faces;
        CHECK(unpackMesh(bytes, b, &faces) && faces.size() == want.faces.size());
        CHECK(b.vertices.size() == want.vertices.size() && b.edges.size() == want.edges.size() && b.faces.size() == want.faces.size());
        CHECK(b.nextCurve() == want.nextCurve());
        auto same = [](const Vec3& p, const Vec3& q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
        for (size_t i = 0; i < b.vertices.size(); ++i) {
            CHECK(same(b.vertices[i].p, want.vertices[i].p) && b.vertices[i].paint.size() == want.vertices[i].paint.size());
            for (size_t k = 0; k < b.vertices[i].paint.size(); ++k)
                CHECK(b.vertices[i].paint[k].material == want.vertices[i].paint[k].material && b.vertices[i].paint[k].weight == want.vertices[i].paint[k].weight &&
                      b.vertices[i].paint[k].scale == want.vertices[i].paint[k].scale);
        }
        for (size_t i = 0; i < b.edges.size(); ++i) {
            const Edge &p = b.edges[i], &q = want.edges[i];
            CHECK(p.v[0] == q.v[0] && p.v[1] == q.v[1] && p.soft == q.soft && p.smooth == q.smooth && p.hidden == q.hidden && p.curve == q.curve);
        }
        bool holes = false;
        for (size_t i = 0; i < b.faces.size(); ++i) {
            const Face &p = b.faces[i], &q = want.faces[i];
            holes = holes || !p.holes.empty();
            CHECK(p.outer == q.outer && p.holes == q.holes && p.hidden == q.hidden && (p.normal - q.normal).length() < 1e-15);
            for (int s = 0; s < 2; ++s) {
                const FaceSide &x = s ? p.back : p.front, &y = s ? q.back : q.front;
                CHECK(x.material == y.material && same(x.axis, y.axis) && x.tex.valid == y.tex.valid && x.tex.shared == y.tex.shared &&
                      x.tex.projected == y.tex.projected && same(x.tex.origin, y.tex.origin) && same(x.tex.u, y.tex.u) && same(x.tex.v, y.tex.v));
                CHECK(x.tex.cornerLoops == y.tex.cornerLoops && x.tex.cornerPos.size() == y.tex.cornerPos.size() && x.tex.cornerFix.size() == y.tex.cornerFix.size());
            }
        }
        CHECK(holes);
        // the file round it
        const std::string file = writeBodyFile("{\"mesh\":0}", {bytes, bytes});
        BodyFile bf;
        CHECK(isBodyFile(file) && readBodyFile(file, bf) && bf.json == "{\"mesh\":0}" && bf.meshes.size() == 2 && bf.meshes[1] == bytes);
        for (size_t n = 0; n < file.size(); n += 7) readBodyFile(std::string_view(file).substr(0, n), bf);
        // cut short, or any byte of it another: never a mesh that names what isn't there
        for (size_t n = 0; n < bytes.size(); n += 11) CHECK(!unpackMesh(std::string_view(bytes).substr(0, n), b));
        for (size_t i = 0; i < bytes.size(); ++i)
            for (int bit : {1, 0x80, 0xFF}) {
                std::string bad = bytes;
                bad[i] = char(bad[i] ^ bit);
                std::vector<Id> ff;
                if (!unpackMesh(bad, b, &ff)) continue;
                const Id nv = Id(b.vertices.size());
                bool ok = true;
                for (const Vertex& v : b.vertices) ok = ok && std::isfinite(v.p.x + v.p.y + v.p.z);
                for (const Edge& e : b.edges) ok = ok && e.v[0] >= 0 && e.v[1] >= 0 && e.v[0] < nv && e.v[1] < nv;
                for (const Face& f : b.faces) {
                    for (Id v : f.outer) ok = ok && v >= 0 && v < nv;
                    for (const auto& h : f.holes)
                        for (Id v : h) ok = ok && v >= 0 && v < nv;
                }
                CHECK(ok);
            }
    });

    test("erasing the edge between two faces in one plane joins them, either way round", [&] {
        Mesh m;
        rect(m, 0, 0, 2, 2);
        rect(m, 2, 0, 4, 2);
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive && m.faceInteriorPoint(f).x > 2) m.reverseFace(f);
        m.eraseEdge(m.findEdge(m.findVertex({2, 0, 0}), m.findVertex({2, 2, 0})), true);
        CHECK_EQ(m.aliveFaceCount(), 1);
        CHECK(std::fabs(totalArea(m) - 8) < 1e-9);
        CHECK_EQ(m.aliveEdgeCount(), 4); // the points left on the outline go too
        // A wall standing on the edge goes, the floor joins.
        Mesh w;
        rect(w, 0, 0, 2, 2);
        rect(w, 2, 0, 4, 2);
        w.drawPolyline({{2, 0, 0}, {2, 2, 0}, {2, 2, 1}, {2, 0, 1}}, true);
        CHECK_EQ(w.aliveFaceCount(), 3);
        w.eraseEdge(w.findEdge(w.findVertex({2, 0, 0}), w.findVertex({2, 2, 0})), true);
        CHECK_EQ(w.aliveFaceCount(), 1);
        CHECK(std::fabs(totalArea(w) - 8) < 1e-9);
    });
    test("edges moved or pasted onto a face are joined to it", [&] {
        Document d;
        Mesh& m = d.mesh();
        rect(m, 0, 0, 2, 2);
        const std::vector<Id> line = m.drawSegments({{{5, 0, 0}, {5, 2, 0}}});
        std::set<Id> vs;
        for (Id e : line) vs.insert(m.edges[e].v[0]), vs.insert(m.edges[e].v[1]);
        d.beginOp("Move");
        d.mesh().transformVertices(vs, Mat4::translation({-4, 0, 0}), true);
        d.commitOp();
        CHECK_EQ(d.mesh().aliveFaceCount(), 2);
        CHECK_EQ(d.mesh().aliveEdgeCount(), 7);
        // Pasted: its own vertices on top of the face's corners and outline.
        d.beginOp("Paste");
        Mesh& p = d.mesh();
        const Id a = p.addVertexRaw({0, 0, 0}), b = p.addVertexRaw({1, 1, 0}), c = p.addVertexRaw({0.5, 2, 0});
        p.addEdgeRaw(a, b);
        p.addEdgeRaw(b, c);
        d.commitOp();
        // The left half is cut in three by the two new lines.
        CHECK_EQ(d.mesh().aliveFaceCount(), 4);
        CHECK(std::fabs(totalArea(d.mesh()) - 4) < 1e-9);
        // A line just lying inside a face (touching nothing) stays a line on it.
        d.beginOp("Draw");
        Mesh& q = d.mesh();
        q.addEdgeRaw(q.addVertexRaw({1.5, 0.5, 0}), q.addVertexRaw({1.7, 0.6, 0}));
        d.commitOp();
        CHECK_EQ(d.mesh().aliveFaceCount(), 4);
    });


    test("units: display precision and length snapping", [&] {
        Units u;
        u.unit = LengthUnit::Millimeters;
        u.precision = 0;
        CHECK(u.format(1.23456) == "1235mm");
        u.precision = 2;
        CHECK(u.format(1.23456) == "1234.56mm");
        u.unit = LengthUnit::Meters;
        u.precision = 0; // exactly what was chosen, no hidden minimum
        CHECK(u.format(1.23456) == "1m");
        u.precision = 3;
        CHECK(u.format(1.23456) == "1.235m");
        CHECK(u.snapped(1.23456) == 1.23456); // off
        u.snap = Units::Snap::Precision;  // a thousandth of a meter
        CHECK(std::fabs(u.snapped(1.23456) - 1.235) < 1e-12);
        u.unit = LengthUnit::Millimeters;
        u.precision = 1; // 0.1 mm
        CHECK(std::fabs(u.snapped(0.0123456) - 0.0123) < 1e-12);
        u.snap = Units::Snap::Step;
        u.snapStep = 0.25;
        CHECK(std::fabs(u.snapped(1.13) - 1.25) < 1e-12 && std::fabs(u.snapped(-0.3) + 0.25) < 1e-12);
        u.unit = LengthUnit::Feet;
        u.precision = 0;
        u.snap = Units::Snap::Precision; // whole inches
        CHECK(std::fabs(u.snapped(0.03) - 0.0254) < 1e-12);
        CHECK_EQ(Units::defaultPrecision(LengthUnit::Meters), 3);
    });


    test("drawing over or copying hidden geometry shows it", [&] {
        Mesh m;
        rect(m, 0, 0, 2, 2);
        const Id e = m.findEdge(m.findVertex({0, 0, 0}), m.findVertex({2, 0, 0}));
        m.edges[e].hidden = true;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) m.faces[f].hidden = m.faces[f].alive;
        // A copy (Ctrl+Move) of the hidden face and edges is visible.
        std::set<Id> faces;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) faces.insert(f);
        std::set<Id> nf, ne, nv;
        m.duplicate(faces, {}, nf, ne, nv);
        bool shown = !nf.empty();
        for (Id f : nf) shown = shown && !m.faces[f].hidden;
        for (Id x : ne) shown = shown && !m.edges[x].hidden;
        CHECK(shown);
        // Drawing over the hidden edge shows it.
        m.drawLine({0, 0, 0}, {2, 0, 0});
        CHECK(!m.edges[m.findEdge(m.findVertex({0, 0, 0}), m.findVertex({2, 0, 0}))].hidden);
    });

    // ---- push/pull leaves no ghost faces -----------------------------------
    {
        auto faceAt = [](const Mesh& m, Vec3 p, Vec3 n) {
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && m.faces[f].normal.dot(n) > 0.99 && std::fabs(m.facePlane(f).distance(p)) < 1e-6 &&
                    m.pointInFace(f, p, false))
                    return f;
            return kNone;
        };
        // Coplanar faces overlapping each other (double faces).
        auto overlaps = [](const Mesh& m) {
            int n = 0;
            for (Id a = 0; a < (Id)m.faces.size(); ++a)
                for (Id b = a + 1; b < (Id)m.faces.size(); ++b) {
                    if (!m.faces[a].alive || !m.faces[b].alive) continue;
                    if (std::fabs(m.faces[a].normal.dot(m.faces[b].normal)) < 1 - 1e-6) continue;
                    if (!m.facePlane(a).coincident(m.facePlane(b), 1e-5)) continue;
                    if (m.pointInFace(b, m.faceInteriorPoint(a), false) || m.pointInFace(a, m.faceInteriorPoint(b), false)) ++n;
                }
            return n;
        };
        // Every face of a closed box points away from its centre.
        auto outward = [](const Mesh& m, Vec3 c) {
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && (m.faceInteriorPoint(f) - c).dot(m.faces[f].normal) <= 0) return false;
            return true;
        };
        test("push/pull: a pocket pushed in two steps onto the back wall cuts a clean hole", [&] {
            Mesh m;
            rect(m, 0, 0, 2, 2);
            m.pushPull(faceAt(m, {1, 1, 0}, {0, 0, -1}), -2);
            m.drawPolyline({{0.5, 0, 0.5}, {1.5, 0, 0.5}, {1.5, 0, 1.5}, {0.5, 0, 1.5}}, true);
            m.pushPull(faceAt(m, {1, 0, 1}, {0, -1, 0}), -1);
            m.pushPull(faceAt(m, {1, 1, 1}, {0, -1, 0}), -1); // the floor lands on the back wall
            CHECK_EQ(overlaps(m), 0);
            CHECK(faceAt(m, {1, 2, 1}, {0, 1, 0}) == kNone);  // no face left across the hole
            CHECK(faceAt(m, {0.2, 2, 0.2}, {0, 1, 0}) != kNone); // the back wall around it stays
            CHECK_EQ(m.aliveFaceCount(), 10);
        });
        test("push/pull: two boxes side by side share no hidden wall, flush tops merge", [&] {
            Mesh m;
            rect(m, 0, 0, 4, 2);
            m.drawLine({2, 0, 0}, {2, 2, 0});
            m.pushPull(faceAt(m, {1, 1, 0}, {0, 0, -1}), -1);
            m.pushPull(faceAt(m, {3, 1, 0}, {0, 0, -1}), -2);
            CHECK(outward(m, {2.5, 1, 0.75}));
            CHECK_EQ(overlaps(m), 0);
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive) CHECK(m.faceArea(f) > 1e-6);
            Id upper = faceAt(m, {2, 1, 1.5}, {-1, 0, 0}); // the taller box's wall above the step
            CHECK(upper != kNone && std::fabs(m.faceArea(upper) - 2) < 1e-9);
            CHECK(faceAt(m, {2, 1, 0.5}, {1, 0, 0}) == kNone && faceAt(m, {2, 1, 0.5}, {-1, 0, 0}) == kNone);
            // Push the tall one down flush with the low one: one box.
            m.pushPull(faceAt(m, {3, 1, 2}, {0, 0, 1}), -1);
            CHECK_EQ(overlaps(m), 0);
            Id top = faceAt(m, {2, 1, 1}, {0, 0, 1});
            CHECK(top != kNone && std::fabs(m.faceArea(top) - 8) < 1e-9);
            CHECK_EQ(m.aliveFaceCount(), 5); // 4 walls and the top (the bottoms were used up)
        });
        test("push/pull: a rectangle next to another on the ground grows an outward box", [&] {
            Mesh m;
            rect(m, 0, 0, 2, 2);
            rect(m, 2, 0, 4, 2);
            m.pushPull(faceAt(m, {1, 1, 0}, {0, 0, -1}), -1);
            Id top = faceAt(m, {1, 1, 1}, {0, 0, 1});
            CHECK(top != kNone);
            CHECK(faceAt(m, {1, 0, 0.5}, {0, -1, 0}) != kNone);
            CHECK(faceAt(m, {0, 1, 0.5}, {-1, 0, 0}) != kNone);
        });
        test("cleanup: zero-area faces, self-cancelling holes and duplicates go", [&] {
            Mesh m;
            rect(m, 0, 0, 1, 1);
            Id f = onlyFace(m);
            std::vector<Id> loop = m.faces[f].outer;
            // A ghost copy of the face and a "face with itself as a hole".
            m.faces.push_back(m.faces[f]);
            Face h = m.faces[f];
            h.holes = {std::vector<Id>(loop.rbegin(), loop.rend())};
            m.faces.push_back(h);
            m.touch();
            CHECK(m.removeDegenerateFaces() >= 2);
            CHECK_EQ(m.aliveFaceCount(), 1);
            CHECK(std::fabs(totalArea(m) - 1) < 1e-9);
        });
    }

    // ---- smooth surfaces and screw threads ---------------------------------------
    {
        auto circleAt = [](Mesh& m, double r, int n, double cx = 0, double cy = 0) {
            std::vector<Vec3> pts;
            for (int i = 0; i < n; ++i)
                pts.push_back(Vec3(cx + r * std::cos(2 * kPi * i / n), cy + r * std::sin(2 * kPi * i / n), 0));
            m.drawPolyline(pts, true, m.newCurveId());
        };
        auto sideFaces = [](const Mesh& m) {
            std::set<Id> s;
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && std::fabs(m.faces[f].normal.z) < 0.5) s.insert(f);
            return s;
        };
        auto closed = [](const Mesh& m) {
            for (Id e = 0; e < (Id)m.edges.size(); ++e) {
                if (!m.edges[e].alive) continue;
                int n = 0;
                int dir = 0;
                for (Id f : m.edgeFaces(e))
                    if (m.faces[f].alive) {
                        ++n;
                        dir += m.faceEdgeDirection(f, m.edges[e].v[0], m.edges[e].v[1]);
                    }
                if (n != 2 || dir != 0) return false; // closed, and the faces agree on their front
            }
            return true;
        };
        // A rod: a circle pulled up.
        auto rod = [&](Mesh& m, double r, double h, int n = 24) {
            circleAt(m, r, n);
            const Id f = onlyFace(m);
            m.pushPull(f, h * (m.faces[f].normal.z > 0 ? 1 : -1));
        };
        // A plate with a round hole through it.
        auto plate = [&](Mesh& m, double r, double h, int n = 24) {
            rect(m, -0.1, -0.1, 0.1, 0.1);
            circleAt(m, r, n);
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && m.faces[f].holes.empty()) m.eraseFace(f);
            m.removeOrphanVertices();
            const Id f = onlyFace(m);
            m.pushPull(f, h * (m.faces[f].normal.z > 0 ? 1 : -1));
        };
        auto radialRange = [](const Mesh& m, const std::set<Id>& fs, double& lo, double& hi) {
            lo = 1e9;
            hi = 0;
            for (Id f : fs)
                for (Id v : m.faceVertices(f)) {
                    const Vec3 p = m.pos(v);
                    const double d = std::hypot(p.x, p.y);
                    lo = std::min(lo, d);
                    hi = std::max(hi, d);
                }
        };

        test("clicking a smooth surface takes the faces joined by soft edges", [&] {
            Mesh m;
            rod(m, 0.05, 0.1);
            const std::set<Id> side = sideFaces(m);
            CHECK_EQ((int)side.size(), 24);
            std::set<Id> inner;
            const std::set<Id> got = m.smoothSurface(*side.begin(), &inner);
            CHECK(got == side);
            CHECK_EQ((int)inner.size(), 24); // the soft edges between them, not the circles
            // A cap is flat with drawn edges all round: only itself.
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && !side.count(f)) CHECK_EQ((int)m.smoothSurface(f).size(), 1);
            // Shown again, an edge divides the surface.
            for (Id e : inner) {
                m.edges[e].soft = m.edges[e].smooth = false;
                break;
            }
            CHECK_EQ((int)m.smoothSurface(*side.begin()).size(), 24); // still joined the other way round
            int shown = 0;
            for (Id e : inner)
                if (shown++ == 12) m.edges[e].soft = m.edges[e].smooth = false;
            CHECK((int)m.smoothSurface(*side.begin()).size() < 24);
        });

        test("screw thread: carved into a rod, raised out of it, into a nut's hole", [&] {
            const double r = 0.05, h = 0.1;
            for (int prof = 0; prof <= ScrewThreadParams::Rounded; ++prof)
                for (int inward = 0; inward < 2; ++inward) {
                    Mesh m;
                    rod(m, r, h);
                    const double v0 = solidVolume(m);
                    ScrewThreadParams p;
                    p.profile = (ScrewThreadParams::Profile)prof;
                    p.inward = inward;
                    p.pitch = 0.01;
                    p.depth = 0.006;
                    ScrewThreadResult res;
                    std::string err;
                    const bool ok = screwThread(m, sideFaces(m), p, &res, &err);
                    CHECK(ok);
                    if (!ok) { std::printf("    %s\n", err.c_str()); continue; }
                    CHECK(std::fabs(res.radius - r) < 1e-6 && std::fabs(res.length - h) < 1e-9);
                    CHECK(std::fabs(res.turns - 10) < 1e-9);
                    CHECK(closed(m));
                    const double v1 = solidVolume(m);
                    CHECK(inward ? (v1 < v0 && v1 > v0 * 0.7) : (v1 > v0 && v1 < v0 * 1.3));
                    double lo, hi;
                    radialRange(m, res.faces, lo, hi);
                    if (inward) CHECK(hi <= r + 1e-9 && lo < r - 0.005);
                    else CHECK(lo >= r * std::cos(kPi / 24) - 1e-9 && hi > r + 0.005 && hi <= r + 0.006 + 1e-9);
                    // Crest and root lines are drawn, the rest is smooth.
                    int hard = 0, soft = 0;
                    std::set<Id> es;
                    for (Id f : res.faces)
                        for (Id e : m.faceEdges(f)) es.insert(e);
                    for (Id e : es) (m.edges[e].soft ? soft : hard)++;
                    CHECK(soft > hard);
                    CHECK(prof == ScrewThreadParams::Rounded ? hard == 2 * 48 : hard > 2 * 48);
                    // One click on the thread takes it all (the strips between
                    // crest and root lines join at the ends).
                    CHECK(m.smoothSurface(*res.faces.begin()) == res.faces);
                }
            // A nut: carving into the hole's wall widens it.
            {
                Mesh m;
                plate(m, 0.03, 0.04);
                const double v0 = solidVolume(m);
                const std::set<Id> hole = [&] {
                    std::set<Id> s;
                    for (Id f : sideFaces(m)) {
                        const Vec3 c = m.faceInteriorPoint(f);
                        if (std::hypot(c.x, c.y) < 0.05) s.insert(f);
                    }
                    return s;
                }();
                CHECK_EQ((int)hole.size(), 24);
                ScrewThreadParams p;
                p.pitch = 0.005;
                p.depth = 0.003;
                ScrewThreadResult res;
                std::string err;
                CHECK(screwThread(m, hole, p, &res, &err));
                CHECK(closed(m));
                CHECK(solidVolume(m) < v0 && solidVolume(m) > 0);
                double lo, hi;
                radialRange(m, res.faces, lo, hi);
                CHECK(lo >= 0.03 * std::cos(kPi / 24) - 1e-9 && hi > 0.0325 && hi <= 0.033 + 1e-9);
                // The faces of the thread face into the hole.
                for (Id f : res.faces) {
                    const Vec3 c = m.faceInteriorPoint(f);
                    CHECK(m.faces[f].normal.dot(Vec3(c.x, c.y, 0)) < 0);
                    break;
                }
            }
            // The whole rod selected (caps too), left-hand, two starts.
            {
                Mesh m;
                rod(m, r, h);
                std::set<Id> all;
                for (Id f = 0; f < (Id)m.faces.size(); ++f)
                    if (m.faces[f].alive) all.insert(f);
                ScrewThreadParams p;
                p.starts = 2;
                p.leftHand = true;
                ScrewThreadResult res;
                CHECK(screwThread(m, all, p, &res));
                CHECK(closed(m));
                CHECK(std::fabs(res.turns - 5) < 1e-9);
            }
            // Not round: nothing changes.
            {
                Mesh m;
                rect(m, 0, 0, 1, 1);
                m.pushPull(onlyFace(m), -1);
                const int n = m.aliveFaceCount();
                std::set<Id> all;
                for (Id f = 0; f < (Id)m.faces.size(); ++f)
                    if (m.faces[f].alive) all.insert(f);
                std::string err;
                CHECK(!screwThread(m, all, ScrewThreadParams(), nullptr, &err));
                CHECK(!err.empty() && m.aliveFaceCount() == n);
            }
        });
    }

    // ---- engineering parts: fasteners and gears -------------------------------------
    {
        auto closedSolid = [](const Mesh& m) {
            for (Id e = 0; e < (Id)m.edges.size(); ++e) {
                if (!m.edges[e].alive) continue;
                int n = 0, dir = 0;
                for (Id f : m.edgeFaces(e))
                    if (m.faces[f].alive) {
                        ++n;
                        dir += m.faceEdgeDirection(f, m.edges[e].v[0], m.edges[e].v[1]);
                    }
                if (n != 2 || dir != 0) return false;
            }
            return true;
        };
        auto bounds = [](const Mesh& m, Vec3& mn, Vec3& mx) {
            bool any;
            m.bounds(mn, mx, any);
        };
        test("fasteners: every size and kind is a closed solid on the ground", [&] {
            const auto& sizes = metricSizes();
            CHECK_EQ(metricSizeIndex("M6"), 8);
            CHECK_EQ(metricSizeIndex("M7"), -1);
            for (int k = 0; k < kFastenerKindCount; ++k)
                for (int i = 0; i < (int)sizes.size(); ++i) {
                    FastenerParams p;
                    p.kind = FastenerKind(k);
                    p.size = i;
                    p.length = 4 * sizes[i].d * 0.001;
                    p.segments = 24;
                    Mesh m;
                    std::string name, err;
                    const bool ok = buildFastener(p, m, &name, &err);
                    CHECK(ok);
                    if (!ok) {
                        std::printf("    %s %s: %s\n", fastenerKindName(p.kind), sizes[i].name, err.c_str());
                        continue;
                    }
                    CHECK(closedSolid(m));
                    CHECK(solidVolume(m) > 0);
                    CHECK(name.find(sizes[i].name) != std::string::npos);
                    Vec3 mn, mx;
                    bounds(m, mn, mx);
                    CHECK(std::fabs(mn.z) < 1e-12);
                    CHECK(std::fabs(mn.x + mx.x) < 1e-6 && std::fabs(mn.y + mx.y) < 1e-6);
                }
        });
        test("fasteners: an M6 hex bolt and nut have ISO sizes and mate", [&] {
            FastenerParams p;
            p.size = metricSizeIndex("M6");
            p.length = 0.03;
            Mesh bolt;
            std::string name;
            CHECK(buildFastener(p, bolt, &name));
            CHECK(name == "Hex Bolt M6 × 30");
            Vec3 mn, mx;
            bounds(bolt, mn, mx);
            CHECK(std::fabs(mx.z - 0.034) < 1e-9);                  // 30 under the head + k 4
            CHECK(std::fabs((mx.x - mn.x) - 0.010) < 1e-9);         // 10 across flats
            CHECK(std::fabs((mx.y - mn.y) - 0.020 / std::sqrt(3.0)) < 1e-9); // across corners
            const double depth = metricThreadDepth(0.001);
            CHECK(std::fabs(depth - 0.000541266) < 1e-8);
            // The shank: crest at 3 mm, root at 3 mm less the thread depth.
            double lo = 1e9, hi = 0;
            for (Id v = 0; v < (Id)bolt.vertices.size(); ++v)
                if (bolt.vertices[v].alive && bolt.pos(v).z < 0.029) {
                    const double r = std::hypot(bolt.pos(v).x, bolt.pos(v).y);
                    lo = std::min(lo, r);
                    hi = std::max(hi, r);
                }
            CHECK(hi <= 0.003 + 1e-9 && hi > 0.003 - 1e-6);
            CHECK(std::fabs(lo - (0.003 - depth)) < 1e-6);
            // A plain shank is much lighter.
            Mesh plain;
            p.thread = false;
            CHECK(buildFastener(p, plain));
            CHECK(plain.aliveFaceCount() * 20 < bolt.aliveFaceCount());

            p.kind = FastenerKind::HexNut;
            p.thread = true;
            Mesh nut;
            CHECK(buildFastener(p, nut, &name));
            CHECK(name == "Hex Nut M6");
            bounds(nut, mn, mx);
            CHECK(std::fabs(mx.z - 0.0052) < 1e-9);
            lo = 1e9, hi = 0;
            for (Id v = 0; v < (Id)nut.vertices.size(); ++v)
                if (nut.vertices[v].alive) {
                    const double r = std::hypot(nut.pos(v).x, nut.pos(v).y);
                    if (r < 0.004) {
                        lo = std::min(lo, r);
                        hi = std::max(hi, r);
                    }
                }
            // The hole: minor diameter D1 = d - 1.0825 P, roots at d (where the bolt's crest is).
            CHECK(std::fabs(lo - (0.003 - depth)) < 1e-6);
            CHECK(hi <= 0.003 + 1e-9 && hi > 0.003 - 1e-6);

            p.kind = FastenerKind::SquareNut;
            Mesh sq;
            CHECK(buildFastener(p, sq));
            bounds(sq, mn, mx);
            CHECK(std::fabs((mx.x - mn.x) - 0.010) < 1e-9 && std::fabs((mx.y - mn.y) - 0.010) < 1e-9);
            CHECK(std::fabs(mx.z - 0.005) < 1e-9);
        });
        test("fasteners: fine pitch, left hand, countersunk length, bad sizes", [&] {
            FastenerParams p;
            p.size = metricSizeIndex("M8");
            p.kind = FastenerKind::ThreadedRod;
            p.length = 0.02;
            p.finePitch = true;
            p.leftHand = true;
            Mesh m;
            std::string name, err;
            CHECK(buildFastener(p, m, &name, &err));
            CHECK(name == "Threaded Rod M8×1 × 20 LH");
            CHECK(closedSolid(m));
            p.kind = FastenerKind::Countersunk;
            p.finePitch = p.leftHand = false;
            p.length = 0.004; // less than the M8 head
            Mesh c;
            CHECK(!buildFastener(p, c, &name, &err) && !err.empty());
            p.length = 0.02;
            CHECK(buildFastener(p, c, &name, &err));
            Vec3 mn, mx;
            bounds(c, mn, mx);
            CHECK(std::fabs(mx.z - 0.02) < 1e-9);                  // overall length
            CHECK(std::fabs((mx.x - mn.x) - 0.01792) < 1e-4);       // head Ø 17.92
            p.kind = FastenerKind::SocketCap;
            p.length = 0.0001;
            CHECK(!buildFastener(p, c, &name, &err));
            p.size = 99;
            CHECK(!buildFastener(p, c, &name, &err));
            p.size = 0;
            p.kind = FastenerKind::Washer;
            Mesh w;
            CHECK(buildFastener(p, w, &name));
            CHECK(name == "Washer M1" && closedSolid(w));
        });
        test("gears: involute spur gear sizes, symmetry, tooth thickness", [&] {
            for (int z : {8, 12, 20, 41, 42, 60, 120})
                for (double pa : {14.5, 20.0, 25.0}) {
                    GearParams p;
                    p.module = 0.001;
                    p.teeth = z;
                    p.pressureAngle = pa;
                    p.bore = z >= 12 ? 0.003 : 0;
                    Mesh m;
                    GearInfo gi;
                    std::string name, err;
                    const bool ok = buildGear(p, m, &name, &gi, &err);
                    CHECK(ok);
                    if (!ok) {
                        std::printf("    z%d %g°: %s\n", z, pa, err.c_str());
                        continue;
                    }
                    CHECK(closedSolid(m));
                    CHECK(std::fabs(gi.pitchDiameter - 0.001 * z) < 1e-12);
                    CHECK(std::fabs(gi.outsideDiameter - 0.001 * (z + 2)) < 1e-12);
                    CHECK(std::fabs(gi.rootDiameter - 0.001 * (z - 2.5)) < 1e-12);
                    double lo = 1e9, hi = 0;
                    for (Id v = 0; v < (Id)m.vertices.size(); ++v)
                        if (m.vertices[v].alive) {
                            const double r = std::hypot(m.pos(v).x, m.pos(v).y);
                            if (r > 0.002) lo = std::min(lo, r);
                            hi = std::max(hi, r);
                        }
                    CHECK(std::fabs(hi - gi.outsideDiameter / 2) < 1e-9);
                    CHECK(std::fabs(lo - gi.rootDiameter / 2) < 1e-9);
                    // Tooth thickness on the pitch circle: half the circular pitch.
                    p.flankSteps = 64;
                    std::vector<Vec2> o = spurGearOutline(p);
                    const double r = gi.pitchDiameter / 2;
                    std::vector<double> cross;
                    for (size_t i = 0; i < o.size(); ++i) {
                        const Vec2 a = o[i], b = o[(i + 1) % o.size()];
                        const double ra = std::hypot(a.x, a.y), rb = std::hypot(b.x, b.y);
                        if ((ra - r) * (rb - r) > 0 || ra == rb) continue;
                        const double t = (r - ra) / (rb - ra);
                        const Vec2 q = a + (b - a) * t;
                        const double ang = std::atan2(q.y, q.x);
                        if (std::fabs(ang) < kPi / z) cross.push_back(ang);
                    }
                    CHECK_EQ((int)cross.size(), 2);
                    if (cross.size() == 2) CHECK(std::fabs(std::fabs(cross[1] - cross[0]) * r - kPi * 0.001 / 2) < 1e-6);
                    CHECK(gi.undercut == (z < 2 / std::pow(std::sin(pa * kPi / 180), 2)));
                    CHECK(name == "Spur Gear m1 z" + std::to_string(z));
                }
            GearParams p;
            p.teeth = 6;
            p.pressureAngle = 35;
            Mesh m;
            std::string err;
            CHECK(!buildGear(p, m, nullptr, nullptr, &err) && !err.empty()); // pointed teeth
            p.teeth = 20;
            p.pressureAngle = 20;
            p.bore = 0.05;
            CHECK(!buildGear(p, m, nullptr, nullptr, &err)); // bore bigger than the gear
        });
        test("gears: a rack is a closed solid of n circular pitches", [&] {
            GearParams p;
            p.kind = GearKind::Rack;
            p.module = 0.002;
            p.teeth = 10;
            Mesh m;
            std::string name;
            GearInfo gi;
            CHECK(buildGear(p, m, &name, &gi));
            CHECK(closedSolid(m));
            CHECK(name == "Gear Rack m2 × 10");
            Vec3 mn, mx;
            bool any;
            m.bounds(mn, mx, any);
            CHECK(std::fabs((mx.x - mn.x) - 10 * kPi * 0.002) < 1e-9);
            CHECK(std::fabs((mx.y - mn.y) - (3 + 1) * 0.002) < 1e-9); // 3m to the pitch line + addendum
            CHECK(std::fabs(mx.z - 0.008) < 1e-12 && std::fabs(mn.z) < 1e-12);
            // 4 faces per tooth on top (2 flanks, a tip, a root) plus the ends and bottom.
            CHECK(m.aliveFaceCount() > 40);
        });
        test("gears: sized by eye, placed meshing with each other", [&] {
            CHECK_EQ(gearTeethForDiameter(0.001, 0.0204), 20);
            CHECK_EQ(gearTeethForDiameter(0.002, 0.003), 6); // at least 6
            CHECK_EQ(rackTeethForLength(0.002, 0.063), 10);
            CHECK(std::fabs(gearCentreDistance(0.001, 20, 31) - 0.0255) < 1e-12);
            // The bottom face's outline (z = 0) in the part's own XY.
            auto bottom = [](const Mesh& m) {
                std::vector<Vec2> best;
                for (Id f = 0; f < (Id)m.faces.size(); ++f) {
                    const Face& F = m.faces[f];
                    if (!F.alive || F.normal.z > -0.9 || F.outer.size() <= best.size()) continue;
                    best.clear();
                    for (Id v : F.outer) best.push_back({m.pos(v).x, m.pos(v).y});
                }
                return best;
            };
            auto inside = [](const std::vector<Vec2>& poly, Vec2 q) {
                bool in = false;
                for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
                    if ((poly[i].y > q.y) != (poly[j].y > q.y) &&
                        q.x < (poly[j].x - poly[i].x) * (q.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x)
                        in = !in;
                return in;
            };
            // b placed by gearMeshPlacement next to a: they do not overlap (a
            // little backlash leaves room), and b's teeth reach into a's.
            auto check = [&](GearParams a, GearParams b) {
                a.bore = b.bore = 0;
                a.backlash = b.backlash = 0.04 * a.module;
                a.flankSteps = b.flankSteps = 12;
                Mesh ma, mb;
                CHECK(buildGear(a, ma) && buildGear(b, mb));
                Mat4 xf;
                std::string err;
                CHECK(gearMeshPlacement(a, b, xf, &err));
                const std::vector<Vec2> pa = bottom(ma), pb0 = bottom(mb);
                std::vector<Vec2> pb;
                for (const Vec2& q : pb0) {
                    const Vec3 w = xf.transformPoint(Vec3(q.x, q.y, 0));
                    pb.push_back({w.x, w.y});
                }
                int overlaps = 0;
                for (const Vec2& q : pb) overlaps += inside(pa, q);
                for (const Vec2& q : pa) overlaps += inside(pb, q);
                CHECK_EQ(overlaps, 0);
                // Engaged: some point of b lies within a's outside, past its root... i.e. between
                // a's teeth (the convex hull reaches over b).
                int engaged = 0;
                for (const Vec2& q : pb) {
                    // inside a's tip envelope: a's outline grown to its tips
                    if (a.kind == GearKind::Spur) engaged += std::hypot(q.x, q.y) < a.module * (a.teeth / 2.0 + 1) - 0.5 * a.module;
                    else {
                        const double hp = 3 * a.module, top = (hp - a.module) / 2 + a.module; // rack tips
                        engaged += q.y < top - 0.5 * a.module && std::fabs(q.x) < a.teeth * kPi * a.module / 2;
                    }
                }
                CHECK(engaged > 0);
            };
            for (int za : {12, 17, 20, 33})
                for (int zb : {9, 14, 20, 41}) {
                    GearParams a, b;
                    a.module = b.module = 0.002;
                    a.teeth = za;
                    b.teeth = zb;
                    check(a, b);
                    b.kind = GearKind::Rack;
                    b.teeth = 12;
                    check(a, b); // a rack under the gear
                    std::swap(a, b);
                    b.teeth = zb;
                    check(a, b); // a gear on the rack
                }
            GearParams a, b;
            b.module = 0.0015;
            Mat4 xf;
            std::string err;
            CHECK(!gearMeshPlacement(a, b, xf, &err) && err.find("module") != std::string::npos);
            a.kind = b.kind = GearKind::Rack;
            b.module = a.module;
            CHECK(!gearMeshPlacement(a, b, xf, &err));
        });
        test("gears: bevel gears for shafts at right angles", [&] {
            // Inside a closed mesh: an odd number of faces along a ray.
            auto inside = [](const Mesh& m, const Vec3& p) {
                const Ray r{p, Vec3(0.3141, 0.2718, 0.9123).normalized()};
                int n = 0;
                for (Id f = 0; f < (Id)m.faces.size(); ++f) {
                    double t;
                    if (m.faces[f].alive && m.rayFace(f, r, t) && t > 1e-9) ++n;
                }
                return n % 2 == 1;
            };
            for (auto [z1, z2] : std::vector<std::pair<int, int>>{{20, 20}, {15, 30}, {30, 15}, {12, 40}, {24, 24}})
                for (double bore : {0.0, 0.004}) {
                    GearParams a;
                    a.kind = GearKind::Bevel;
                    a.module = 0.002;
                    a.teeth = z1;
                    a.mateTeeth = z2;
                    a.faceWidth = 0;
                    a.bore = bore;
                    a.backlash = 0.05 * a.module;
                    Mesh ma;
                    GearInfo gi;
                    std::string name, err;
                    const bool ok = buildGear(a, ma, &name, &gi, &err);
                    CHECK(ok);
                    if (!ok) {
                        std::printf("    bevel %d/%d: %s\n", z1, z2, err.c_str());
                        continue;
                    }
                    CHECK(closedSolid(ma));
                    CHECK(name == "Bevel Gear m2 z" + std::to_string(z1) + "-" + std::to_string(z2));
                    CHECK(std::fabs(gi.coneAngle - std::atan2(z1, z2) * 180 / kPi) < 1e-9);
                    CHECK(std::fabs(gi.pitchDiameter - 0.002 * z1) < 1e-12);
                    Vec3 mn, mx;
                    bool any;
                    ma.bounds(mn, mx, any);
                    CHECK(std::fabs(mn.z) < 1e-12);                                  // on the ground
                    CHECK(std::fabs((mx.x - mn.x) / 2 - gi.outsideDiameter / 2) < 2e-4); // tips (between teeth a little less)
                    // The mate, placed: apexes together, shafts square, teeth not in each other.
                    GearParams b = a;
                    b.teeth = z2;
                    b.mateTeeth = z1;
                    Mesh mb;
                    CHECK(buildGear(b, mb));
                    Mat4 xf;
                    CHECK(gearMeshPlacement(a, b, xf, &err));
                    const BevelGeometry ga = bevelGeometry(a), gb = bevelGeometry(b);
                    CHECK((xf.transformPoint(Vec3(0, 0, gb.apexHeight)) - Vec3(0, 0, ga.apexHeight)).length() < 1e-12);
                    CHECK(std::fabs(xf.transformDir(Vec3(0, 0, 1)).dot(Vec3(0, 0, 1))) < 1e-12);
                    // a's large-end pitch point (on +X) lies on b's large-end pitch circle.
                    const Vec3 pa(ga.pitchRadius, 0, 1.25 * a.module * std::sin(ga.coneAngle));
                    const Vec3 inB = xf.inverted().transformPoint(pa);
                    CHECK(std::fabs(std::hypot(inB.x, inB.y) - gb.pitchRadius) < 1e-12);
                    CHECK(std::fabs(inB.z - 1.25 * b.module * std::sin(gb.coneAngle)) < 1e-12);
                    int clash = 0, near = 0;
                    for (const Vertex& v : mb.vertices)
                        if (v.alive) {
                            const Vec3 w = xf.transformPoint(v.p);
                            clash += inside(ma, w);
                            near += std::hypot(w.x, w.y) < ga.pitchRadius + a.module && w.x > 0 && std::fabs(w.y) < 3 * a.module;
                        }
                    for (const Vertex& v : ma.vertices)
                        if (v.alive) clash += inside(mb, xf.inverted().transformPoint(v.p));
                    CHECK_EQ(clash, 0);
                    CHECK(near > 0); // b's teeth reach in among a's
                    b.mateTeeth = z1 + 1;
                    CHECK(!gearMeshPlacement(a, b, xf, &err));
                }
            GearParams a;
            a.kind = GearKind::Bevel;
            a.teeth = a.mateTeeth = 20;
            a.faceWidth = 0.02; // more than half the cone distance (14 mm)
            Mesh m;
            std::string err;
            CHECK(!buildGear(a, m, nullptr, nullptr, &err) && err.find("half the cone") != std::string::npos);
        });
        test("gear notches: standard teeth by module mesh with standard gears", [&] {
            auto circlePts = [](Mesh& m, double r, int n, double cx) {
                std::vector<Vec3> pts;
                for (int i = 0; i < n; ++i) pts.push_back(Vec3(cx + r * std::cos(2 * kPi * i / n), r * std::sin(2 * kPi * i / n), 0));
                m.drawPolyline(pts, true, m.newCurveId());
                for (Id f = 0; f < (Id)m.faces.size(); ++f)
                    if (m.faces[f].alive && m.faces[f].normal.z < 0) m.reverseFace(f);
            };
            GearNotchParams p;
            p.module = 0.001;
            // A circle about 21 mm across becomes a 21-tooth involute gear.
            Mesh m;
            circlePts(m, 0.0104, 48, 0);
            GearNotchResult r;
            std::string err;
            CHECK(gearNotch(m, {onlyFace(m)}, {}, p, &r, &err));
            CHECK_EQ(r.teeth, 21);
            CHECK_EQ(r.circles, 1);
            CHECK(std::fabs(r.pitchDiameter - 0.021) < 1e-12);
            CHECK_EQ(m.aliveFaceCount(), 1);
            double lo = 1, hi = 0;
            for (Id v = 0; v < (Id)m.vertices.size(); ++v)
                if (m.vertices[v].alive) {
                    lo = std::min(lo, m.pos(v).length());
                    hi = std::max(hi, m.pos(v).length());
                }
            CHECK(std::fabs(hi - 0.0115) < 1e-9);     // tips at r + m
            CHECK(std::fabs(lo - 0.00925) < 1e-9);    // roots at r - 1.25 m
            // The same as Draw > Mechanical > Spur Gear's outline.
            GearParams gp;
            gp.module = 0.001;
            gp.teeth = 21;
            gp.flankSteps = p.curveSegments;
            CHECK_EQ((int)m.faces[onlyFace(m)].outer.size(), (int)spurGearOutline(gp).size());
            // A straight line: whole teeth at exactly π·m, its ends kept.
            Mesh l;
            rect(l, 0, -0.01, 0.05, 0);
            const Id top = l.findEdge(l.findVertex(Vec3(0, 0, 0)), l.findVertex(Vec3(0.05, 0, 0)));
            GearNotchParams q;
            q.module = 0.002;
            CHECK(gearNotch(l, {}, {top}, q, &r, &err));
            CHECK_EQ(r.teeth, 7); // 50 mm / 6.28 mm
            CHECK(l.findVertex(Vec3(0, 0, 0)) != kNone && l.findVertex(Vec3(0.05, 0, 0)) != kNone);
            double ymax = -1, ymin = 1;
            for (Id v = 0; v < (Id)l.vertices.size(); ++v)
                if (l.vertices[v].alive && l.pos(v).y > -0.009) {
                    ymax = std::max(ymax, l.pos(v).y);
                    ymin = std::min(ymin, l.pos(v).y);
                }
            CHECK(std::fabs(ymax - 0.002) < 1e-9);   // m above the line
            CHECK(std::fabs(ymin + 0.0025) < 1e-9);  // 1.25 m below it
            // Without fitting, a circle keeps its size and the teeth stretch a little.
            Mesh c;
            circlePts(c, 0.0104, 48, 0);
            p.fitCircles = false;
            CHECK(gearNotch(c, {onlyFace(c)}, {}, p, &r, &err));
            CHECK_EQ(r.circles, 0);
            CHECK_EQ(r.teeth, (int)std::lround(2 * 48 * 0.0104 * std::sin(kPi / 48) / (kPi * 0.001)));
        });
        test("rotors: every kind is a closed solid on the ground, sized as asked", [&] {
            for (int k = 0; k < kRotorKindCount; ++k)
                for (double D : {0.02, 0.2, 2.0}) {
                    const RotorParams p = rotorDefaults(RotorKind(k), D);
                    Mesh m;
                    std::string name, err;
                    RotorInfo info;
                    const bool ok = buildRotor(p, m, &name, &info, &err);
                    CHECK(ok);
                    if (!ok) {
                        std::printf("    %s Ø%g: %s\n", rotorKindName(RotorKind(k)), D, err.c_str());
                        continue;
                    }
                    CHECK(closedSolid(m) && isSolid(m) && solidVolume(m) > 0);
                    Vec3 mn, mx;
                    bounds(m, mn, mx);
                    CHECK(std::fabs(mn.z) < 1e-12);
                    CHECK(std::fabs(mx.z - info.height) < 1e-9);
                    // As wide as asked (to the facets of a disc: a little under).
                    const double w = std::max(mx.x - mn.x, mx.y - mn.y);
                    CHECK(w <= D * 1.0001 && w > D * 0.9);
                    double rMax = 0;
                    for (const Vertex& v : m.vertices)
                        if (v.alive) rMax = std::max(rMax, std::hypot(v.p.x, v.p.y));
                    CHECK(rMax <= D / 2 * 1.0001 && rMax > D / 2 * 0.99);
                    CHECK(name.find(rotorKindName(RotorKind(k))) != std::string::npos || k == int(RotorKind::CentrifugalImpeller));
                }
        });
        test("rotors: propellers by pitch, hand, duct; impellers by shroud", [&] {
            RotorParams p = rotorDefaults(RotorKind::MarinePropeller, 0.2);
            Mesh m;
            std::string name, err;
            RotorInfo info;
            CHECK(buildRotor(p, m, &name, &info, &err));
            CHECK(name == "Marine Propeller 3×Ø200 P180");
            CHECK(std::fabs(info.pitchRatio - 0.9) < 1e-12);
            // Constant pitch: tan φ = P / 2πr, steepest at the hub.
            CHECK(info.rootAngle > info.tipAngle && std::fabs(info.tipAngle - std::atan2(0.18, 2 * kPi * 0.1) * 180 / kPi) < 1e-9);
            CHECK(info.areaRatio > 0.3 && info.areaRatio < 0.8);
            // Left hand: the mirror image, the same volume.
            const double v = solidVolume(m);
            p.leftHand = true;
            Mesh lh;
            CHECK(buildRotor(p, lh, &name, nullptr, &err) && name == "Marine Propeller 3×Ø200 P180 LH");
            CHECK(std::fabs(solidVolume(lh) - v) < 1e-6 * v);
            // Ducted: the blades reach into a nozzle round them.
            p.leftHand = false;
            p.ducted = true;
            Mesh d;
            CHECK(buildRotor(p, d, &name, nullptr, &err) && isSolid(d) && solidVolume(d) > v);
            // A pitched-blade turbine at 90° is a paddle (no pitch to tell).
            p = rotorDefaults(RotorKind::PitchedBladeTurbine, 0.2);
            p.bladeAngle = 90;
            CHECK(buildRotor(p, m, &name, &info, &err) && info.pitchRatio == 0 && info.tipAngle == 90);
            // Impellers: open, semi-open with splitters, closed; radial and forward-curved blades.
            for (ImpellerShroud s : {ImpellerShroud::Open, ImpellerShroud::SemiOpen, ImpellerShroud::Closed})
                for (double b2 : {25.0, 90.0, 140.0}) {
                    p = rotorDefaults(RotorKind::CentrifugalImpeller, 0.2);
                    p.shroud = s;
                    p.outletAngle = b2;
                    p.splitters = s == ImpellerShroud::SemiOpen;
                    Mesh im;
                    const bool ok = buildRotor(p, im, &name, &info, &err);
                    CHECK(ok && isSolid(im));
                    if (!ok) std::printf("    impeller %d %g: %s\n", int(s), b2, err.c_str());
                }
            p = rotorDefaults(RotorKind::CentrifugalImpeller, 0.2);
            p.inletAngle = p.outletAngle = 90;
            CHECK(buildRotor(p, m, &name, &info, &err) && std::fabs(info.wrapAngle) < 1e-9); // radial blades: straight
            // Bad sizes are refused, with a reason.
            p = rotorDefaults(RotorKind::MarinePropeller, 0.2);
            p.bore = p.hubDiameter;
            CHECK(!buildRotor(p, m, &name, nullptr, &err) && !err.empty());
            p = rotorDefaults(RotorKind::AxialFan, 0.2);
            p.blades = 24;
            p.bladeWidth = 0.2;
            p.hubLength = 0.002;
            CHECK(!buildRotor(p, m, &name, nullptr, &err) && !err.empty());
            p = rotorDefaults(RotorKind::CentrifugalImpeller, 0.2);
            p.inletDiameter = 0.01;
            CHECK(!buildRotor(p, m, &name, nullptr, &err) && !err.empty());
        });
    }

    test("align vertices: grid, overlapping lines become one, slit faces rebuilt", [] {
        auto tJunctions = [](const Mesh& m) {
            int n = 0;
            for (Id e = 0; e < (Id)m.edges.size(); ++e) {
                if (!m.edges[e].alive) continue;
                const Vec3 a = m.pos(m.edges[e].v[0]), d = m.pos(m.edges[e].v[1]) - a;
                for (Id v = 0; v < (Id)m.vertices.size(); ++v) {
                    if (!m.vertices[v].alive || m.edges[e].has(v) || m.vertexEdges(v).empty()) continue;
                    const double t = (m.pos(v) - a).dot(d) / d.dot(d);
                    if (t > 1e-6 && t < 1 - 1e-6 && (a + d * t - m.pos(v)).length() < 1e-7) ++n;
                }
            }
            return n;
        };
        auto faceAt = [](const Mesh& m, Vec3 p) {
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && std::fabs(m.facePlane(f).distance(p)) < 1e-6 && m.pointInFace(f, p, false)) return f;
            return kNone;
        };
        // Drift below a micrometer goes to the grid.
        {
            Mesh m;
            m.drawPolyline({{0, 0, 3e-7}, {1, 0, -2e-7}, {1, 1, 4e-7}, {0, 1, 0}}, true);
            m.alignVertices({}, 1e-6);
            for (const Vertex& v : m.vertices)
                if (v.alive) CHECK(v.p.z == 0);
        }
        // The same line twice, split at different points (pentagon_cap.forma):
        // a face running into the slit between them, and lines drawn over it
        // that do not divide it.
        {
            Mesh m;
            m.drawPolyline({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, true);
            const Id a = m.findVertex({0, 0, 0}), b = m.findVertex({1, 0, 0});
            const Id x = m.addVertexRaw({0.3, 0, 0}), y = m.addVertexRaw({0.7, 0, 0});
            m.addEdgeRaw(a, x);
            m.addEdgeRaw(x, y);
            m.addEdgeRaw(y, b); // a-b and a-x-y-b overlap
            CHECK(tJunctions(m) > 0);
            m.alignVertices({}, 1e-6);
            CHECK_EQ(tJunctions(m), 0);
            CHECK(m.findEdge(a, b) == kNone);
            CHECK(faceAt(m, {0.5, 0.5, 0}) != kNone);
            m.drawLine({0.5, 0, 0}, {0.5, 1, 0});
            CHECK_EQ(m.aliveFaceCount(), 2);
        }
        // Push/pull back flush leaves no point inside an edge once committed.
        {
            Document d;
            Mesh& m = d.mesh();
            d.beginOp("draw");
            m.drawPolyline({{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, true);
            m.drawLine({0, 0.8, 0}, {1, 0.8, 0});
            m.drawPolyline({{0.3, 0.4, 0}, {0.7, 0.4, 0}, {0.7, 0.8, 0}, {0.3, 0.8, 0}}, true);
            m.drawLine({0.4, 0.8, 0}, {0.4, 0.9, 0});
            d.commitOp();
            d.beginOp("up");
            Id g = m.pushPull(faceAt(m, {0.35, 0.45, 0}), 0.1);
            d.commitOp();
            d.beginOp("down");
            m.pushPull(g, -0.1);
            d.commitOp();
            CHECK_EQ(tJunctions(m), 0);
        }
    });

    test("humanoid preset: a whole body, hands of five fingers named as Spatia knows them, joined", [] {
        Skeleton sk;
        const int added = humanoid::addHumanoid(sk, Vec3(0, 0, 0), 1.75);
        CHECK(added == 5 + 2 * (4 + 15 + 4));
        for (bool left : {true, false})
            for (int f = 0; f < 5; ++f)
                for (int s = 0; s < 3; ++s) CHECK(sk.find(humanoid::fingerName(f, s, left)) != kNone);
        CHECK(sk.find("thumb.01.L") != kNone && sk.find("little.03.R") != kNone && sk.find("toes.L") != kNone);
        CHECK(sk.bones[sk.find("index.01.L")].parent == sk.find("hand.L"));
        CHECK(sk.bones[sk.find("index.02.L")].parent == sk.find("index.01.L"));
        // each bone starts where its parent ends (but the shoulders, legs and thumbs, which start beside it)
        for (Id b = 0; b < (Id)sk.bones.size(); ++b) {
            const Id p = sk.bones[b].parent;
            const std::string n = sk.bones[b].name;
            if (p == kNone || n.rfind("shoulder", 0) == 0 || n.rfind("upper_leg", 0) == 0 || n.rfind("thumb.01", 0) == 0 || n.rfind("index.01", 0) == 0 ||
                n.rfind("middle.01", 0) == 0 || n.rfind("ring.01", 0) == 0 || n.rfind("little.01", 0) == 0)
                continue;
            CHECK(sk.bones[b].head.nearlyEquals(sk.bones[p].tail, 1e-9));
        }
        CHECK(std::fabs(sk.bones[sk.find("head")].tail.z - 1.75) < 1e-9);
        CHECK(humanoid::addHumanoid(sk, Vec3(), 1.75) == 0);   // (again: nothing new)
        // joined points: the elbow is the upper arm's tail and the lower arm's head
        CHECK(sk.pointsAt(sk.bones[sk.find("lower_arm.L")].head).size() == 2);
    });

    test("pose mode: bones turn the weighted model, nothing of it lost at rest", [] {
        Document d;
        Mesh& m = d.state.mesh;
        const Id v = m.addVertexRaw(Vec3(0, 0, 2));
        Bone b;
        b.name = "arm", b.head = Vec3(0, 0, 0), b.tail = Vec3(0, 0, 1);
        const Id bone = d.state.skeleton.add(b);
        d.state.skeleton.setWeight(v, bone, 1);
        d.enterPose();
        CHECK(d.posing());
        // a quarter turn about the bone's own X: its tail (and the vertex) swing off the Z axis
        std::vector<Mat4> turns(1, Mat4::rotation(Vec3(1, 0, 0), M_PI / 2));
        d.setPoseTurns(turns);
        const Vec3 p = d.state.mesh.vertices[v].p;
        CHECK(std::fabs(p.z) < 1e-9 && std::fabs(std::fabs(p.y) - 2) < 1e-9);
        CHECK(std::fabs(std::fabs(d.boneTail(bone).y) - 1) < 1e-9);
        CHECK(d.state.skeleton.bones[bone].tail.nearlyEquals(Vec3(0, 0, 1), 1e-12));   // (the rest, kept)
        d.beginOp("an edit");   // (an edit: back at rest first)
        d.commitOp();
        CHECK(!d.posing() && d.state.mesh.vertices[v].p.nearlyEquals(Vec3(0, 0, 2), 1e-12));
    });

    test("bones packed into a component with their geometry: cloned with it, baked when opened, out when exploded", [] {
        ModelState st;
        // a column of two edges, a bone along each, the top vertex weighted to the upper bone
        const std::vector<Id> lo = st.mesh.drawLine(Vec3(2, 0, 0), Vec3(2, 0, 1)), hi = st.mesh.drawLine(Vec3(2, 0, 1), Vec3(2, 0, 2));
        Bone a, b;
        a.name = "low", a.head = Vec3(2, 0, 0), a.tail = Vec3(2, 0, 1);
        const Id A = st.skeleton.add(a);
        b.name = "up", b.parent = A, b.head = Vec3(2, 0, 1), b.tail = Vec3(2, 0, 2);
        const Id B = st.skeleton.add(b);
        const Id top = st.mesh.findVertex(Vec3(2, 0, 2));
        st.skeleton.setWeight(top, B, 1);
        Selection sel;
        sel.edges.insert(lo.begin(), lo.end());
        sel.edges.insert(hi.begin(), hi.end());
        sel.bones = {A, B};
        const Id inst = makeComponent(st, sel, "Arm");
        CHECK(inst != kNone);
        const ComponentDef& d = st.defs[st.instances[inst].def];
        CHECK(st.skeleton.empty() && d.skeleton.bones.size() == 2 && d.skeleton.bones[1].parent == 0);
        // in the component's own coordinates (its axes at the box's lowest corner: the column's foot)
        CHECK(d.skeleton.bones[0].head.nearlyEquals(Vec3(0, 0, 0), 1e-9) && d.skeleton.bones[1].tail.nearlyEquals(Vec3(0, 0, 2), 1e-9));
        const Id topIn = d.mesh.findVertex(Vec3(0, 0, 2));
        const VertexWeights* w = d.skeleton.weightsOf(topIn);
        CHECK(topIn != kNone && w && w->bone[0] == 1 && w->weight[0] == 1.0f);   // (the weight went in with it)
        // a copy shares it; opening one bakes the bones to where it stands, closing puts them back
        const Id copy = cloneInstance(st, inst);
        st.instances[copy].xf = Mat4::translation(Vec3(10, 0, 0)) * st.instances[copy].xf;
        openComponent(st, copy);
        CHECK(&st.activeSkeleton() == &st.defs[st.instances[copy].def].skeleton);
        CHECK(st.activeSkeleton().bones[0].head.nearlyEquals(Vec3(12, 0, 0), 1e-9));
        closeComponent(st);
        CHECK(st.defs[st.instances[copy].def].skeleton.bones[0].head.nearlyEquals(Vec3(0, 0, 0), 1e-9));
        // Make Unique gives a copy its own rig
        makeUnique(st, {copy});
        CHECK(st.instances[copy].def != st.instances[inst].def && st.defs[st.instances[copy].def].skeleton.bones.size() == 2);
        // exploded, the bones come back out, where they stand, the weight on the vertex that came out
        explodeInstance(st, copy);
        const Id lowOut = st.skeleton.find("low");   // (the two moved in before are still in the list, dead)
        CHECK(lowOut != kNone && st.skeleton.bones[lowOut].alive && st.skeleton.bones[lowOut].head.nearlyEquals(Vec3(12, 0, 0), 1e-9));
        const VertexWeights* back = st.skeleton.weightsOf(st.mesh.findVertex(Vec3(12, 0, 2)));
        CHECK(back && back->weight[0] == 1.0f && st.skeleton.bones[back->bone[0]].name == "up");
    });

    test("skinning a component with several bones: they go inside it, its geometry weighted to them all", [] {
        ModelState st;
        ComponentDef d;
        d.name = "Body";
        d.mesh.drawLine(Vec3(0, 0, 0), Vec3(0, 0, 1));
        d.mesh.drawLine(Vec3(0, 0, 1), Vec3(0, 0, 2));
        st.defs.push_back(d);
        Instance in;
        in.def = 0;
        in.xf = Mat4::translation(Vec3(5, 0, 0));
        st.instances.push_back(in);
        Bone a, b;
        a.name = "low", a.head = Vec3(5, 0, 0), a.tail = Vec3(5, 0, 1);
        const Id A = st.skeleton.add(a);
        b.name = "up", b.parent = A, b.head = Vec3(5, 0, 1), b.tail = Vec3(5, 0, 2);
        const Id B = st.skeleton.add(b);
        st.skeleton.bind(0, A);   // (rigid before: skinned after)
        CHECK(packRigInto(st, 0, {A, B}));
        const Skeleton& sk = st.defs[0].skeleton;
        CHECK(st.skeleton.empty() && st.skeleton.bindings.empty() && sk.bones.size() == 2);
        CHECK(sk.bones[0].head.nearlyEquals(Vec3(0, 0, 0), 1e-9));   // (in the component's coordinates)
        const VertexWeights* foot = sk.weightsOf(st.defs[0].mesh.findVertex(Vec3(0, 0, 0)));
        const VertexWeights* knee = sk.weightsOf(st.defs[0].mesh.findVertex(Vec3(0, 0, 1)));
        const VertexWeights* head = sk.weightsOf(st.defs[0].mesh.findVertex(Vec3(0, 0, 2)));
        CHECK(foot && foot->bone[0] == 0 && foot->weight[0] == 1.0f);
        CHECK(head && head->bone[0] == 1 && head->weight[0] == 1.0f);
        CHECK(knee && knee->bone[1] != kNone && std::fabs(knee->weight[0] - 0.5f) < 1e-6);   // (the joint: shared, it bends smoothly)
    });

    test("material graph to surface shader", [] {
        // every template compiles to a surface() and its parameters read as Forma's shader properties
        for (const std::string& name : graphTemplates()) {
            std::string glsl, err;
            CHECK(compileGraph(graphTemplate(name), glsl, &err));
            CHECK(glsl.find("void surface(inout Surface s)") != std::string::npos);
            CHECK(glsl.rfind(graphShaderMark(), 0) == 0);
        }
        std::string glsl;
        MaterialGraph g = graphTemplate("Glow Pulse");
        CHECK(compileGraph(g, glsl));
        const std::vector<ShaderProp> props = parseShaderProps(glsl);
        CHECK_EQ((int)props.size(), 2);
        bool colour = false, speed = false;
        for (const ShaderProp& p : props) {
            if (p.name == "_GlowColor") colour = p.isColor && p.components == 3;
            if (p.name == "_Speed") speed = p.components == 1 && p.max == 10 && p.def[0] == 2;
        }
        CHECK(colour && speed);
        CHECK(glsl.find("s.emission = ") != std::string::npos && glsl.find("s.metallic =") == std::string::npos);

        // "any" sockets: a colour times a number is a colour
        MaterialGraph h;
        const int c = h.add("color"), f = h.add("float"), mul = h.add("multiply"), out = h.add("output");
        CHECK(h.connect(c, 0, mul, 0) && h.connect(f, 0, mul, 1) && h.connect(mul, 0, out, 0));
        CHECK_EQ(h.outputSizes().at(mul)[0], 3);
        CHECK(compileGraph(h, glsl) && glsl.find("vec3 n" + std::to_string(mul) + "_0 = (n" + std::to_string(c) + "_0 * vec3(n" + std::to_string(f) + "_0))") != std::string::npos);
        // no loops, no unnamed sockets
        CHECK(!h.connect(mul, 0, mul, 1));
        CHECK(!h.connect(c, 0, f, 0));   // (a constant's value has no socket)
        // a bad parameter name and a missing output are refused, with a reason
        MaterialGraph bad;
        const int p = bad.add("param_float"), o = bad.add("output");
        bad.node(p)->options["name"] = "_Time";
        bad.connect(p, 0, o, 1);
        std::string err;
        CHECK(!compileGraph(bad, glsl, &err) && !err.empty());
        bad.remove(o);
        CHECK(!compileGraph(bad, glsl, &err));
    });

    // ---- hidden lines and blueprints ------------------------------------------------------------------------
    auto hlBox = [](Mesh& m, double x0, double y0, double x1, double y1, double h) {
        rect(m, x0, y0, x1, y1);
        m.pushPull(onlyFace(m), -h);
    };
    auto count = [](const Projection& p, bool hidden) {
        int n = 0;
        for (const auto& s : p.segments) n += s.hidden == hidden;
        return n;
    };
    test("hidden lines: a box from the front and in iso", [&] {
        Document doc;
        hlBox(doc.state.mesh, 0, 0, 2, 1, 1);
        ProjectionOptions po;
        namedView("front", po.dir, po.up);
        Projection p = projectHiddenLines(doc, projectionParts(doc, true), po);
        // The front face's four edges; the back ones fall on them, the side ones end on.
        CHECK_EQ(count(p, false), 4);
        CHECK_EQ(count(p, true), 0);
        CHECK(std::fabs(p.mx.x - p.mn.x - 2) < 1e-9 && std::fabs(p.mx.y - p.mn.y - 1) < 1e-9);
        po.dir = Vec3(1, 1, -1);
        p = projectHiddenLines(doc, projectionParts(doc, true), po);
        CHECK_EQ(count(p, false), 9); // three faces seen
        CHECK_EQ(count(p, true), 3);  // the corner at the back
        po.hidden = false;
        p = projectHiddenLines(doc, projectionParts(doc, true), po);
        CHECK_EQ(count(p, true), 0);
        // Faces filled: the three seen sides... and their backs' far ones behind them, back to front.
        po.faces = true;
        p = projectHiddenLines(doc, projectionParts(doc, true), po);
        CHECK_EQ((int)p.faces.size(), 6);
    });
    test("hidden lines: an edge partly behind another solid", [&] {
        Document doc;
        Mesh front, back;
        hlBox(front, 0, 0, 2, 1, 1);   // in front (y 0..1)
        hlBox(back, 1, 2, 3, 3, 0.5);  // behind it (y 2..3), half of it sticking out on the right
        ProjectionPart a, b;
        a.mesh = &front;
        b.mesh = &back;
        ProjectionOptions po;
        namedView("front", po.dir, po.up);
        const Projection p = projectHiddenLines(doc, {a, b}, po);
        // The back box's top front edge (z 0.5, x 1..3): hidden for x 1..2, seen for x 2..3.
        bool hid = false, vis = false;
        for (const auto& s : p.segments) {
            if (std::fabs(s.a.y - 0.5) > 1e-5 || std::fabs(s.b.y - 0.5) > 1e-5) continue;
            const double x0 = std::min(s.a.x, s.b.x), x1 = std::max(s.a.x, s.b.x);
            if (s.hidden && std::fabs(x0 - 1) < 1e-5 && std::fabs(x1 - 2) < 1e-5) hid = true;
            if (!s.hidden && std::fabs(x0 - 2) < 1e-5 && std::fabs(x1 - 3) < 1e-5) vis = true;
        }
        CHECK(hid);
        CHECK(vis);
        // Only the selection: a selected face brings its own edges and nothing else.
        Document one;
        hlBox(one.state.mesh, 0, 0, 1, 1, 1);
        for (Id f = 0; f < (Id)one.state.mesh.faces.size(); ++f)
            if (one.state.mesh.faces[f].alive && one.state.mesh.faces[f].normal.z > 0.99) one.selection.faces.insert(f);
        ProjectionOptions top;
        namedView("top", top.dir, top.up);
        const Projection q = projectHiddenLines(one, projectionParts(one), top);
        CHECK_EQ(count(q, false), 4);
    });
    test("blueprint: scale, sheet, dimensions", [&] {
        CHECK(scaleText(0.02) == "1:50");
        CHECK(scaleText(2) == "2:1");
        CHECK(scaleText(1) == "1:1");
        CHECK(dimensionText(0.4) == "400");
        CHECK(dimensionText(1.2345) == "1234.5");
        Document doc;
        hlBox(doc.state.mesh, 0, 0, 2, 1, 1);
        BlueprintOptions o;
        o.title = "Box";
        Blueprint bp = makeBlueprint(doc, projectionParts(doc, true), o);
        CHECK(bp.fits);
        CHECK(std::fabs(bp.size.x - 2) < 1e-9 && std::fabs(bp.size.y - 1) < 1e-9 && std::fabs(bp.size.z - 1) < 1e-9);
        // A standard scale, and the drawing on a standard sheet.
        bool standard = false;
        for (double r : standardScales()) standard |= std::fabs(r - bp.ratio) < 1e-12;
        CHECK(standard);
        double W, H;
        sheetSize(bp.sheet, W, H);
        CHECK(bp.sheets.size() == 1 && !bp.perView && bp.names[0] == "All views");
        CHECK(bp.sheets[0].width == W && bp.sheets[0].height == H);
        // The overall sizes are dimensioned, the title is in the title block.
        std::set<std::string> texts;
        for (const auto& t : bp.sheets[0].texts) texts.insert(t.text);
        CHECK(texts.count("2000") && texts.count("1000"));
        CHECK(texts.count("Box") && texts.count(scaleText(bp.ratio)) && texts.count("Front view") && texts.count("Top view"));
        // Every line on the sheet.
        bool inside = true;
        for (const auto& l : bp.sheets[0].lines)
            for (const Vec2& q : l.pts) inside &= q.x >= -1e-9 && q.y >= -1e-9 && q.x <= W + 1e-9 && q.y <= H + 1e-9;
        CHECK(inside);
        // A chosen sheet and scale are kept; too small a sheet for them is said.
        o.sheet = 0;
        o.ratio = 0.02;
        bp = makeBlueprint(doc, projectionParts(doc, true), o);
        CHECK(bp.sheet == 0 && bp.ratio == 0.02 && bp.fits);
        o.ratio = 1;
        bp = makeBlueprint(doc, projectionParts(doc, true), o);
        CHECK(!bp.fits && bp.sheets.size() == 1);
        // Bigger: at 1:10 on A3 the views don't fit one sheet together, so each gets its own (numbered n/N,
        // each with its overall sizes, the same sheet and scale); one sheet only, it doesn't fit.
        o.sheet = 1;
        o.ratio = 0.1;
        bp = makeBlueprint(doc, projectionParts(doc, true), o);
        CHECK(bp.fits && bp.perView && bp.sheets.size() == 4 && bp.sheet == 1 && bp.ratio == 0.1);
        CHECK(bp.names.size() == 4 && bp.names[0] == "Front view" && bp.names[1] == "Top view" && bp.names[2] == "Left view" &&
              bp.names[3] == "Isometric view");
        for (size_t i = 0; i < bp.sheets.size(); ++i) {
            std::set<std::string> t;
            for (const auto& x : bp.sheets[i].texts) t.insert(x.text);
            CHECK(t.count(std::to_string(i + 1) + "/4") && t.count("Box") && t.count("1:10"));
            CHECK(bp.sheets[i].width == 420 && bp.sheets[i].height == 297);
            if (i < 3) CHECK(t.count(i == 2 ? "1000" : "2000") && t.count("1000"));
        }
        o.layout = BlueprintOptions::Single;
        CHECK(!makeBlueprint(doc, projectionParts(doc, true), o).fits);
        // Asked for: a sheet each even where all would fit one; and automatic picks one sheet when they fit.
        o.layout = BlueprintOptions::PerView;
        o.sheet = -1, o.ratio = 0;
        bp = makeBlueprint(doc, projectionParts(doc, true), o);
        CHECK(bp.fits && bp.perView && bp.sheets.size() == 4);
        o.iso = false;
        CHECK(makeBlueprint(doc, projectionParts(doc, true), o).sheets.size() == 3);
        o.iso = true;
        o.layout = BlueprintOptions::Automatic;
        CHECK(makeBlueprint(doc, projectionParts(doc, true), o).sheets.size() == 1);
        // No dimensions: no dimension values.
        o.ratio = 0;
        o.dimensions = false;
        bp = makeBlueprint(doc, projectionParts(doc, true), o);
        texts.clear();
        for (const auto& t : bp.sheets[0].texts) texts.insert(t.text);
        CHECK(!texts.count("2000"));
    });


    // ---- UV mapping: packing and unpacking, shared maps ------------------------------------------------------------
    auto tiles = [](double w, double h) {
        Material t;
        t.name = "Tiles";
        t.texture.data = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1});
        t.texture.worldWidth = w, t.texture.worldHeight = h;
        return t;
    };
    // Same texture position: equal up to whole tiles.
    auto sameTile = [](const Vec2& a, const Vec2& b) {
        const Vec2 d = a - b;
        return std::fabs(d.x - std::round(d.x)) < 1e-6 && std::fabs(d.y - std::round(d.y)) < 1e-6;
    };
    test("texture stays put when packed into a component, opened, closed and exploded", [&] {
        Document doc;
        ModelState& st = doc.state;
        st.materials.push_back(tiles(0.37, 0.23));
        hlBox(st.mesh, 0.31, 0.47, 1.3, 0.9, 0.7); // (its corner off the tile grid)
        for (Face& F : st.mesh.faces)
            if (F.alive) F.front.material = 0;
        // Where every face's texture lies in the world: uv at its corners.
        auto worldUv = [&](const ModelState& s) {
            std::vector<std::pair<Vec3, Vec2>> out;
            auto add = [&](const Mesh& m, const Mat4& xf) {
                for (const Face& F : m.faces)
                    if (F.alive && F.front.material == 0)
                        for (Id v : F.outer) out.push_back({xf.transformPoint(m.pos(v)), faceTexCoord(F, true, m.pos(v), &s.materials[0])});
            };
            add(s.mesh, Mat4());
            for (const PlacedInstance& p : placedInstances(s)) add(s.defs[p.def].mesh, p.xf);
            std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
                return std::make_tuple(a.first.x, a.first.y, a.first.z, a.second.x) < std::make_tuple(b.first.x, b.first.y, b.first.z, b.second.x);
            });
            return out;
        };
        auto same = [&](const std::vector<std::pair<Vec3, Vec2>>& a, const std::vector<std::pair<Vec3, Vec2>>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                // (the same corner of each face: matched by position, its uv among that corner's faces)
                bool found = false;
                for (size_t j = 0; j < b.size() && !found; ++j)
                    found = (a[i].first - b[j].first).length() < 1e-9 && (a[i].second - b[j].second).length() < 1e-9;
                if (!found) return false;
            }
            return true;
        };
        const auto before = worldUv(st);
        Selection all;
        for (Id f = 0; f < (Id)st.mesh.faces.size(); ++f)
            if (st.mesh.faces[f].alive) all.faces.insert(f);
        const Id inst = makeComponent(st, all, "Box");
        CHECK(inst != kNone);
        CHECK(same(before, worldUv(st)));
        // Moved, opened, closed: the texture goes with it.
        st.instances[inst].xf = Mat4::translation(Vec3(0.123, -0.456, 0.789)) * Mat4::rotation(Vec3(0, 0, 1), 0.3) * st.instances[inst].xf;
        const auto moved = worldUv(st);
        openComponent(st, inst);
        std::vector<std::pair<Vec3, Vec2>> open;
        for (const Face& F : st.defs[st.instances[inst].def].mesh.faces)
            if (F.alive)
                for (Id v : F.outer) {
                    const Mesh& m = st.defs[st.instances[inst].def].mesh;
                    open.push_back({m.pos(v), faceTexCoord(F, true, m.pos(v), &st.materials[0])});
                }
        CHECK(same(moved, open));
        closeComponent(st);
        CHECK(same(moved, worldUv(st)));
        explodeInstance(st, inst);
        CHECK(same(moved, worldUv(st)));
    });
    test("shared UV map: the inside of a round hole as one surface, whole tiles around", [&] {
        Document doc;
        ModelState& st = doc.state;
        st.materials.push_back(tiles(0.1, 0.05));
        Mesh& m = st.mesh;
        m.drawPolyline({{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}, true);
        const int N = 24;
        const double R = 0.4;
        std::vector<Vec3> circle;
        for (int i = 0; i < N; ++i) circle.push_back(Vec3(R * std::cos(2 * kPi * i / N), R * std::sin(2 * kPi * i / N), 0));
        m.drawPolyline(circle, true);
        // The disc out, the plate pushed up into a slab with a hole through it.
        Id plate = kNone;
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) {
                if (m.faces[f].holes.empty()) m.eraseFace(f);
                else plate = f;
            }
        CHECK(plate != kNone);
        m.pushPull(plate, -0.3);
        std::set<Id> hole;
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            if (!m.faces[f].alive || std::fabs(m.faces[f].normal.z) > 0.1) continue;
            const Vec3 c = m.faceInteriorPoint(f);
            if (std::hypot(c.x, c.y) < R + 1e-6) hole.insert(f);
        }
        CHECK((int)hole.size() == N);
        for (Id f : hole) m.faces[f].front.material = m.faces[f].back.material = 0;
        const SharedUvResult r = shareTextureMap(m, hole, st.materials);
        CHECK(r.faces == N && r.surfaces == 1);
        // Around: perimeter / 0.1 m tiles, rounded to whole ones.
        const double perimeter = N * 2 * R * std::sin(kPi / N);
        CHECK(r.tilesAround == (int)std::lround(perimeter / 0.1));
        // Every edge between two faces of it: the texture runs on (the same uv from both, up to whole tiles at the seam);
        // and away from the seam, exactly the same.
        int joined = 0, seams = 0;
        bool continuous = true;
        for (Id e = 0; e < (Id)m.edges.size(); ++e) {
            if (!m.edges[e].alive) continue;
            std::vector<Id> fs;
            for (Id f : m.edgeFaces(e))
                if (hole.count(f)) fs.push_back(f);
            if (fs.size() != 2) continue;
            for (Id v : m.edges[e].v) {
                const Vec2 a = faceTexCoord(m.faces[fs[0]], true, m.pos(v), &st.materials[0]);
                const Vec2 b = faceTexCoord(m.faces[fs[1]], true, m.pos(v), &st.materials[0]);
                continuous = continuous && sameTile(a, b);
                if ((a - b).length() < 1e-9) ++joined;
                else ++seams;
            }
        }
        CHECK(continuous);
        CHECK(joined == 2 * (N - 1) && seams == 2);
        // It runs around (u) and up (v), the tile's size kept up the wall.
        for (Id f : hole) {
            const TexMap& t = m.faces[f].front.tex;
            CHECK(t.valid && t.shared && m.faces[f].back.tex.shared);
            CHECK(std::fabs(t.u.z) < 1e-9 && std::fabs(std::fabs(t.v.z) - 1 / 0.05) < 1e-6);
        }
        // Painted with another tile size, all of it at once: still one surface, whole tiles around.
        st.materials.push_back(tiles(0.07, 0.07));
        for (Id f : hole) retileSide(m.faces[f].front, &st.materials[0], &st.materials[1]), m.faces[f].front.material = 1;
        const SharedUvResult r2 = shareTextureMap(m, hole, st.materials);
        CHECK(r2.tilesAround == (int)std::lround(perimeter / 0.07));
        // A plain explicit mapping is dropped by painting another material; a shared one is kept, rescaled.
        FaceSide plain;
        plain.tex.valid = true;
        retileSide(plain, &st.materials[0], &st.materials[1]);
        CHECK(!plain.tex.valid);
        FaceSide sh;
        sh.tex.valid = sh.tex.shared = true;
        sh.tex.u = Vec3(10, 0, 0);
        retileSide(sh, &st.materials[0], &st.materials[1]);
        CHECK(sh.tex.valid && std::fabs(sh.tex.u.x - 10 * 0.1 / 0.07) < 1e-9);
    });
    test("shared UV map: an open strip of faces unfolds flat without a seam", [&] {
        Mesh m;
        // Three faces folded like a screen.
        const Id a = m.addVertex({0, 0, 0}), b = m.addVertex({1, 0, 0}), c = m.addVertex({1.5, 0.8, 0}), d = m.addVertex({1.6, 1.8, 0.3});
        const Id a2 = m.addVertex({0, 0, 1}), b2 = m.addVertex({1, 0, 1}), c2 = m.addVertex({1.5, 0.8, 1}), d2 = m.addVertex({1.6, 1.8, 1.3});
        const Id f0 = m.addFaceRaw({a, b, b2, a2}, {}, Vec3(0, -1, 0));
        const Id f1 = m.addFaceRaw({b, c, c2, b2}, {}, Vec3(0.8, -0.5, 0));
        const Id f2 = m.addFaceRaw({c, d, d2, c2}, {}, Vec3(1, -0.1, 0));
        m.touch();
        std::vector<Material> mats(1);
        mats[0].texture.data = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{1});
        mats[0].texture.worldWidth = 0.3;
        for (Id f : {f0, f1, f2}) m.faces[f].front.material = 0;
        const TexMap first = explicitTexMap(m.faces[f0], true, &mats[0]);
        const SharedUvResult r = shareTextureMap(m, {f0, f1, f2}, mats);
        CHECK(r.faces == 3 && r.tilesAround == 0);
        // The first face keeps its mapping; across both folds the same uv from either side.
        CHECK(m.faces[f0].front.tex.u.nearlyEquals(first.u, 1e-12) && m.faces[f0].front.tex.v.nearlyEquals(first.v, 1e-12));
        for (auto [f, g, v] : {std::tuple{f0, f1, b}, {f0, f1, b2}, {f1, f2, c}, {f1, f2, c2}})
            CHECK((faceTexCoord(m.faces[f], true, m.pos(v), &mats[0]) - faceTexCoord(m.faces[g], true, m.pos(v), &mats[0])).length() < 1e-9);
        // Lengths along the surface kept: unfolded, a to c (round the fold, at the bottom) is |ab| + |bc| in metres
        // (tiles 0.3 x 1 m back to metres).
        const double along = (m.pos(b) - m.pos(a)).length() + (m.pos(c) - m.pos(b)).length();
        const Vec2 ua = faceTexCoord(m.faces[f0], true, m.pos(a), &mats[0]), uc = faceTexCoord(m.faces[f2], true, m.pos(c), &mats[0]);
        CHECK(std::fabs(std::hypot((uc.x - ua.x) * 0.3, uc.y - ua.y) - along) < 1e-6);
    });


    // A band of a sphere (it does not unfold flat), of flat four-sided faces: rings of a surface of revolution.
    auto sphereBand = [](Mesh& m, int around, int rings, double fromDeg, double toDeg) {
        std::vector<std::vector<Id>> v(rings + 1);
        for (int i = 0; i <= rings; ++i) {
            const double phi = (20 + 110.0 * i / rings) * kPi / 180; // from near the top down past the middle
            for (int j = 0; j <= around; ++j) {
                const double th = (fromDeg + (toDeg - fromDeg) * j / around) * kPi / 180;
                v[i].push_back(m.addVertex(Vec3(std::sin(phi) * std::cos(th), std::sin(phi) * std::sin(th), std::cos(phi))));
            }
        }
        std::set<Id> faces;
        for (int i = 0; i < rings; ++i)
            for (int j = 0; j < around; ++j) {
                const Vec3 c = (m.pos(v[i][j]) + m.pos(v[i + 1][j + 1])) * 0.5;
                const Id f = m.addFaceRaw({v[i][j], v[i + 1][j], v[i + 1][j + 1], v[i][j + 1]}, {}, c);
                if (f != kNone) faces.insert(f);
            }
        m.touch();
        return faces;
    };
    test("map texture: one surface over a curve that does not unfold flat, joined over every edge", [&] {
        Document doc;
        doc.state.materials.push_back(tiles(0.2, 0.1));
        Mesh& m = doc.state.mesh;
        const std::set<Id> band = sphereBand(m, 10, 6, 0, 150);
        CHECK(band.size() == 60);
        for (Id f : band) m.faces[f].front.material = m.faces[f].back.material = 0;
        TextureProjection o;
        const SharedUvResult r = mapTexture(m, band, doc.state.materials, o);
        CHECK(r.faces == 60 && r.surfaces == 1 && r.tilesAround == 0);
        double stretch = 0;
        const double gap = textureSeamGap(m, band, doc.state.materials, &stretch);
        CHECK(gap < 1e-6);         // no break anywhere
        CHECK(stretch < 2.0);      // a little stretched (it must be somewhere), nowhere much
        int withCorners = 0;
        for (Id f : band) withCorners += m.faces[f].front.tex.hasCorners();
        CHECK(withCorners > 0);    // (faces that are not a plane map's: their corners kept)
        // Moved and turned, the texture goes with it, corners and all.
        const Vec3 probe = m.pos(m.faces[*band.rbegin()].outer[1]) * 0.6 + m.pos(m.faces[*band.rbegin()].outer[3]) * 0.4;
        const Id pf = *band.rbegin();
        const Vec2 uv0 = faceTexCoord(m.faces[pf], true, probe, &doc.state.materials[0]);
        const Mat4 xf = Mat4::translation(Vec3(3, -1, 2)) * Mat4::rotation(Vec3(1, 2, 3).normalized(), 0.7);
        std::set<Id> all;
        for (Id v = 0; v < (Id)m.vertices.size(); ++v) all.insert(v);
        m.transformVertices(all, xf, false);
        CHECK((faceTexCoord(m.faces[pf], true, xf.transformPoint(probe), &doc.state.materials[0]) - uv0).length() < 1e-9);
        CHECK(textureSeamGap(m, band, doc.state.materials) < 1e-6);
        // Painted with other tiles: still joined.
        doc.state.materials.push_back(tiles(0.33, 0.21));
        for (Id f : band) retileSide(m.faces[f].front, &doc.state.materials[0], &doc.state.materials[1]), m.faces[f].front.material = 1;
        CHECK(textureSeamGap(m, band, doc.state.materials) < 1e-6);
    });
    test("map texture: turned in 3D, projected, upright on a wall", [&] {
        std::vector<Material> mats{tiles(0.5, 0.25)};
        Mesh m;
        // A wall facing -Y, 2 x 1 m.
        const Id a = m.addVertex({0, 0, 0}), b = m.addVertex({2, 0, 0}), c = m.addVertex({2, 0, 1}), d = m.addVertex({0, 0, 1});
        const Id wall = m.addFaceRaw({a, b, c, d}, {}, Vec3(0, -1, 0));
        m.faces[wall].front.material = 0;
        m.touch();
        auto du = [&](const Vec3& from, const Vec3& to) {
            return faceTexCoord(m.faces[wall], true, to, &mats[0]) - faceTexCoord(m.faces[wall], true, from, &mats[0]);
        };
        // One surface, not turned: the texture upright (u along the wall, v up), tiles their size.
        TextureProjection o;
        mapTexture(m, {wall}, mats, o);
        CHECK(std::fabs(std::fabs(du({0, 0, 0}, {0.5, 0, 0}).x) - 1) < 1e-9 && std::fabs(du({0, 0, 0}, {0.5, 0, 0}).y) < 1e-9);
        CHECK(std::fabs(du({0, 0, 0}, {0, 0, 0.25}).y - 1) < 1e-9 && std::fabs(du({0, 0, 0}, {0, 0, 0.25}).x) < 1e-9);
        // Turned 30 degrees about Y (the way the wall looks): along the wall the texture rises.
        o.rotationDegrees = Vec3(0, 30, 0);
        mapTexture(m, {wall}, mats, o);
        const Vec2 along = du({0, 0, 0}, {1, 0, 0});
        // (in metres: tiles 0.5 x 0.25; the angle of the texture's u against the wall's run, either way round)
        const double angle = std::atan2(along.y * 0.25, along.x * 0.5) * 180 / kPi;
        CHECK(std::fabs(std::fabs(angle) - 30) < 1e-6 || std::fabs(std::fabs(angle) - 150) < 1e-6);
        // Twice the size: half as many tiles.
        o.rotationDegrees = Vec3();
        o.scale = 2;
        mapTexture(m, {wall}, mats, o);
        CHECK(std::fabs(std::fabs(du({0, 0, 0}, {1, 0, 0}).x) - 1) < 1e-9);
        // Planar, not turned: projected along Y, straight onto the wall (u along X, v up).
        o = TextureProjection();
        o.mode = TextureProjection::Planar;
        mapTexture(m, {wall}, mats, o);
        CHECK(m.faces[wall].front.tex.projected && std::fabs(du({0, 0, 0}, {0.5, 0, 0}).x - 1) < 1e-9 && std::fabs(du({0, 0, 0}, {0, 0, 0.25}).y - 1) < 1e-9);
        // Box: a floor gets the projection from above, the wall from the front.
        const Id e = m.addVertex({0, 0, 0}), f = m.addVertex({0, -1, 0}), g = m.addVertex({2, -1, 0});
        const Id floor = m.addFaceRaw({e, b, g, f}, {}, Vec3(0, 0, 1));
        m.faces[floor].front.material = 0;
        m.touch();
        o.mode = TextureProjection::Box;
        mapTexture(m, {wall, floor}, mats, o);
        const Vec2 fl = faceTexCoord(m.faces[floor], true, {0, -0.25, 0}, &mats[0]) - faceTexCoord(m.faces[floor], true, {0, 0, 0}, &mats[0]);
        CHECK(fl.length() > 0.5); // (the floor's texture runs across it, not edge-on)
        // Planar or box: painting another material keeps it.
        FaceSide s = m.faces[floor].front;
        retileSide(s, &mats[0], &mats[0]);
        CHECK(s.tex.valid);
    });


    test("still classes: func_detail and func_water stay where they are; detail collides, water does not", [&] {
        ModelState st;
        auto add = [&](const char* cls, Vec3 at, bool collides) {
            ComponentDef d;
            d.name = cls;
            solidBox(d.mesh, Vec3(0, 0, 0), Vec3(1, 1, 1));
            st.defs.push_back(std::move(d));
            Instance in;
            in.def = (Id)st.defs.size() - 1;
            in.xf = Mat4::translation(at);
            in.collides = collides;
            in.entity.classname = cls;
            st.instances.push_back(in);
        };
        add("func_detail", Vec3(0, 0, 0), true);
        add("func_water", Vec3(5, 0, 0), true);
        add("func_door", Vec3(10, 0, 0), true);
        CHECK(st.instances[0].entity.still() && !st.instances[0].entity.moves() && st.instances[0].entity.isLive());
        CHECK(st.instances[1].entity.still() && st.instances[1].entity.water() && !st.instances[1].entity.moves());
        CHECK(st.instances[2].entity.moves());
        const auto ents = prepareEntities(st);
        CHECK(ents.size() == 1 && ents[0].props.classname == "func_door");   // (only the door moves)
        CHECK(st.instances[0].alive && st.instances[1].alive);               // (detail and water as they were)
        CollisionWorld w;
        w.buildFromModel(st);
        bool detail = false, water = false;
        for (const auto& t : w.triangles()) {
            const double x = (t.a.x + t.b.x + t.c.x) / 3;
            detail = detail || x < 2, water = water || (x > 4 && x < 7);
        }
        CHECK(detail && !water);   // (a rock is walked into; a pond is swum in)
    });
    test("timeline: a turn by hand is replayed exactly, about its point, past half a turn and twice round", [&] {
        ModelState st;
        st.defs.push_back(ComponentDef{});
        Instance in;
        in.def = 0;
        in.xf = Mat4::translation(Vec3(5, 2, 0)); // a door whose origin is not on its hinge
        st.instances.push_back(in);
        TimelineLayer door;
        door.kind = TimelineLayer::Instance;
        door.target = 0;
        recordKey(st, door, 1);
        st.timeline.layers.push_back(door);
        TimelineLayer& L = st.timeline.layers[0];
        const Vec3 hinge(5, 3, 0), corner(5, 2, 0); // (the hinge line: x = 5, y = 3, upright)
        auto turnBy = [&](double deg) {
            HandTurn h;
            h.axis = Vec3(0, 0, 1), h.pivot = hinge, h.angle = deg * kPi / 180;
            st.instances[0].xf = turnMatrix(h) * st.instances[0].xf;
            addTurn(st.instances[0].turns, h); // (as the Rotate tool does)
        };
        // 270 degrees by hand, in three goes at frame 31.
        turnBy(90), turnBy(90), turnBy(90);
        recordKey(st, L, 31);
        CHECK(L.keys.size() == 2 && L.keys[1].turns.size() == 1 && std::fabs(L.keys[1].turns[0].angle - 1.5 * kPi) < 1e-12);
        CHECK(st.instances[0].turns.empty()); // used up by the keyframe
        auto cornerAt = [&](double frame) {
            applyTimeline(st, frame);
            return st.instances[0].xf.transformPoint(Vec3());
        };
        auto angleAt = [&](double frame) {
            const Vec3 c = cornerAt(frame) - hinge;
            return std::atan2(c.y, c.x) * 180 / kPi; // (the corner starts at -90 degrees about the hinge)
        };
        // Half way: 135 degrees on, the way it was turned (not 45 back the shortest way); the corner stays on its
        // circle round the hinge all the time.
        CHECK(std::fabs(angleAt(16) - 45) < 1e-9);
        for (double f = 1; f <= 31; f += 2.5) CHECK(std::fabs((cornerAt(f) - hinge).length() - (corner - hinge).length()) < 1e-9);
        CHECK(std::fabs(angleAt(6) - (-90 + 45)) < 1e-9);
        // Smooth (the old way): the shortest way, 45 degrees backwards at half way, the origin on a straight line.
        L.keys[0].transition = TimelineKey::Smooth;
        applyTimeline(st, 16);
        CHECK(std::fabs(std::atan2(st.instances[0].xf.at(1, 0), st.instances[0].xf.at(0, 0)) * 180 / kPi - (-45)) < 1e-9);
        L.keys[0].transition = TimelineKey::Precise;
        // Twice round (720 degrees): the same pose at both ends, still turns.
        applyTimeline(st, 31);
        turnBy(90); // to 360 ...
        turnBy(360);
        recordKey(st, L, 61);
        CHECK(L.keys[2].turns.size() == 1 && std::fabs(L.keys[2].turns[0].angle - 2 * kPi * 450 / 360) < 1e-12);
        CHECK(std::fabs(angleAt(31 + 30 * 0.2) - (-180 + 90)) < 1e-9); // a fifth of 450: 90 on from -180
        // Turned again where a keyframe is: on top of it, not instead.
        applyTimeline(st, 31);
        turnBy(-30);
        recordKey(st, L, 31);
        CHECK(std::fabs(L.keys[1].turns[0].angle - 240 * kPi / 180) < 1e-12);
        // A keyframe put in between, at a third: it takes a third of the next one's turn; the motion is the same.
        const double before = angleAt(11);
        applyTimeline(st, 11);
        recordKey(st, L, 11);
        CHECK(L.keys.size() == 4 && std::fabs(L.keys[1].turns[0].angle - 80 * kPi / 180) < 1e-9 &&
              std::fabs(L.keys[2].turns[0].angle - 160 * kPi / 180) < 1e-9);
        CHECK(std::fabs(angleAt(11) - before) < 1e-9);
        CHECK(std::fabs(angleAt(21) - (-90 + 160)) < 1e-9);
        // Easing: in at a quarter is a sixteenth of the way.
        L.keys[0].easing = TimelineKey::EaseIn;
        CHECK(std::fabs(angleAt(1 + 10 * 0.25) - (-90 + 80.0 / 16)) < 1e-9);
        CHECK(std::fabs(easeTween(TimelineKey::EaseOut, 0.5) - 0.75) < 1e-12 && std::fabs(easeTween(TimelineKey::EaseInOut, 0.5) - 0.5) < 1e-12);
        // Moved by hand as well: the turns exact, the move on a straight line, both ends as keyed.
        st.timeline.layers.clear();
        st.instances[0].xf = Mat4();
        st.instances[0].turns.clear();
        TimelineLayer w;
        w.kind = TimelineLayer::Instance;
        w.target = 0;
        recordKey(st, w, 1);
        st.instances[0].xf = Mat4::translation(Vec3(4, 0, 0));
        turnBy(200);
        const Mat4 end = st.instances[0].xf;
        recordKey(st, w, 11);
        st.timeline.layers.push_back(w);
        applyTimeline(st, 11);
        for (int i = 0; i < 16; ++i) CHECK(std::fabs(st.instances[0].xf.m[i] - end.m[i]) < 1e-9);
        // A transform that only turns: the turn it makes.
        HandTurn h;
        CHECK(turnOf(Mat4::translation(Vec3(1, 2, 3)) * Mat4::rotation(Vec3(0, 1, 0), 0.5) * Mat4::translation(Vec3(-1, -2, -3)), h));
        CHECK(std::fabs(h.angle - 0.5) < 1e-9 && h.axis.nearlyEquals(Vec3(0, 1, 0), 1e-9) && std::fabs(h.pivot.x - 1) < 1e-9 && std::fabs(h.pivot.z - 3) < 1e-9);
        CHECK(!turnOf(Mat4::translation(Vec3(1, 0, 0)), h) && !turnOf(Mat4::scale(Vec3(2, 2, 2)), h));
    });

    return g_failed ? 1 : 0;
}
