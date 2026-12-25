// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus' machine simulation and ballistics against what theory says.
#include "core/Ballistics.h"
#include "core/Math.h"
#include "core/Mechanism.h"

#include <chrono>
#include <cmath>
#include <cstdio>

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
// within a share `tol` of b; says both when not
#define NEAR(a, b, tol)                                                                                               \
    do {                                                                                                              \
        ++checks;                                                                                                     \
        const double A = (a), B = (b);                                                                                \
        if (!(std::fabs(A - B) <= (tol) * std::max(std::fabs(B), 1e-12))) {                                           \
            ++failures;                                                                                               \
            std::fprintf(stderr, "%s:%d: %s = %.9g, not %.9g\n", __FILE__, __LINE__, #a, A, B);                       \
        }                                                                                                             \
    } while (0)

static MechAxis slide(const char* name, double mass) {
    MechAxis a;
    a.name = name, a.slides = true, a.inertia = mass;
    return a;
}
static MechAxis turn(const char* name, double inertia) {
    MechAxis a;
    a.name = name, a.inertia = inertia;
    return a;
}
static MechDrive drive(int axis, MechDrive::Kind k, double value) {
    MechDrive d;
    d.name = "drive", d.axis = axis, d.kind = k, d.table = {{0, value}};
    return d;
}
static MechResult run(const Mechanism& m, double seconds, double sample = 1e-3, double tolerance = 1e-4) {
    MechOptions o;
    o.duration = seconds, o.sample = sample, o.tolerance = tolerance;
    MechResult r;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!simulateMechanism(m, o, r, &err)) std::fprintf(stderr, "simulate: %s\n", err.c_str());
    CHECK(r.complete);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  %g s in %.1f ms, %llu steps, %llu tried again\n", seconds, ms, (unsigned long long)r.steps, (unsigned long long)r.rejected);
    if (r.samples.empty()) r.samples.push_back({0, std::vector<double>(m.axes.size()), std::vector<double>(m.axes.size()), {}, {}, {}, {}, {}});
    return r;
}

int main() {
    std::string err;
    {   // a mass on a spring swings at sqrt(k/m), and keeps its energy
        std::printf("spring and mass\n");
        Mechanism m;
        m.axes = {slide("mass", 2)};
        m.axes[0].x = 0.01;
        MechSpring s;
        s.name = "spring", s.a = 0, s.rate = 800;
        m.springs = {s};
        const double T = 2 * kPi / 20;
        const MechResult r = run(m, 10 * T, T / 100, 1e-6);
        NEAR(r.samples.back().x[0], 0.01, 2e-3);
        NEAR(r.springPeak[0], 8, 1e-3);
        CHECK(std::fabs(r.samples[525].x[0]) < 1e-5);   // (a quarter turn on: in the middle)
    }
    {   // a free compression spring lets go where it is unloaded: the speed is the energy it held
        std::printf("spring that pushes\n");
        Mechanism m;
        m.axes = {slide("slug", 0.1)};
        MechSpring s;
        s.name = "spring", s.a = 0, s.rate = 1000, s.length = 0.01, s.free = 0.03, s.pushOnly = true;
        m.springs = {s};
        const MechResult r = run(m, 0.1);
        NEAR(r.samples.back().v[0], std::sqrt(1000 / 0.1) * 0.02, 2e-3);
        CHECK(r.samples.back().spring[0] == 0);
    }
    GearPairParams g;
    g.module = 0.002, g.teethA = 20, g.teethB = 60, g.faceWidth = 0.02;
    {   // the known numbers of a pair of gears
        MechMesh e;
        GearPairInfo i;
        CHECK(gearMesh(g, 0, 1, e, &i, &err));
        NEAR(i.centreDistance, 0.08, 1e-12);
        NEAR(i.contactRatio, 1.67, 0.01);   // (textbooks: 20 and 60 teeth at 20 degrees)
        CHECK(i.backlash == 0 && i.efficiency > 0.98 && i.efficiency < 0.995);
        g.centreDistance = 0.0801;          // a tenth too far: play of 2 da sin(alpha), nearly
        CHECK(gearMesh(g, 0, 1, e, &i, &err));
        NEAR(i.backlash, 2 * 0.0001 * std::sin(20 * kPi / 180), 0.02);
        CHECK(i.contactRatio < 1.67);
        g.centreDistance = 0.0799;
        CHECK(!gearMesh(g, 0, 1, e, &i, &err) && i.backlash < 0);
        g.centreDistance = 0;
    }
    {   // a gear train: the ratio, the torque through it, and what friction takes
        std::printf("gears under load\n");
        Mechanism m;
        m.axes = {turn("pinion", 2e-5), turn("wheel", 1e-3)};
        m.axes[1].load = 12;   // (against the way the pinion turns it)
        MechMesh e;
        GearPairInfo i;
        g.thinning = 1e-4;
        CHECK(gearMesh(g, 0, 1, e, &i, &err));
        m.meshes = {e};
        m.drives = {drive(0, MechDrive::Speed, 50)};
        m.drives[0].table = {{0, 0}, {0.1, 50}};
        const MechResult r = run(m, 0.5);
        double T = 0, w = 0, F = 0;
        int n = 0;
        for (const MechSample& s : r.samples)
            if (s.t > 0.3) T += s.drive[0], w += s.v[1], F += s.mesh[0], ++n;
        NEAR(w / n, -50.0 / 3, 1e-3);
        NEAR(T / n, 4 / i.efficiency, 5e-3);
        NEAR(F / n, 12 / i.baseB, 0.01);
        CHECK(r.meshPeak[0] > F / n);   // (the mesh excites it: more than the steady force)
        NEAR(r.meshPeak[0], run(m, 0.5, 1e-3, 1e-6).meshPeak[0], 0.05);   // (as a hundred times finer says)
        const GearStress st = gearStress(g, F / n);
        NEAR(st.bending, 200 / (0.02 * 0.002 * kPi * (0.154 - 0.912 / 20)), 0.02);   // 200 N at the pitch circle
        NEAR(st.contact, 189.8e3 * 2.495 * std::sqrt(200 / (0.04 * 0.02) * 4 / 3), 0.02);   // (ISO 6336-2: Z_E, Z_H)
    }
    {   // what a motor puts in is what is there afterwards: in the spring, in the wheel, and lost
        std::printf("work\n");
        Mechanism m;
        m.axes = {turn("drum", 2e-6)};
        MechSpring s;
        s.name = "spring", s.a = 0, s.perA = 0.002, s.length = s.free = 0.03, s.rate = 100;
        m.springs = {s};
        m.drives = {drive(0, MechDrive::Speed, 0)};
        m.drives[0].table = {{0, 0}, {0.05, 2 * kPi}};
        const MechResult r = run(m, 0.3, 0.01);
        const double x = 2 * kPi * 0.275;
        NEAR(r.samples.back().x[0], x, 1e-9);
        NEAR(r.samples.back().drive[0], 100 * 0.002 * 0.002 * x, 1e-6);
        NEAR(r.driveWork, 0.5 * 100 * std::pow(0.002 * x, 2) + 0.5 * 2e-6 * 4 * kPi * kPi, 0.01);
    }
    {   // a motor that can only give so much stalls against more, and holds its speed against less
        std::printf("motor with a limit\n");
        Mechanism m;
        m.axes = {turn("shaft", 1e-3)};
        m.drives = {drive(0, MechDrive::Speed, 100)};
        m.drives[0].limit = 2;
        m.axes[0].friction = 1;
        NEAR(run(m, 1).samples.back().v[0], 100, 0.01);
        m.axes[0].friction = 2.5;
        CHECK(std::fabs(run(m, 1).samples.back().v[0]) < 1e-3);
    }
    {   // turned round, a gear first crosses its play
        std::printf("backlash\n");
        Mechanism m;
        m.axes = {turn("a", 2e-5), turn("b", 1e-3)};
        m.axes[1].friction = 5;   // (it stops where it is left)
        MechMesh e;
        CHECK(gearMesh(g, 0, 1, e, nullptr, &err));
        m.meshes = {e};
        MechDrive d = drive(0, MechDrive::Position, 0);
        d.table = {{0, 0}, {0.1, 0.2}, {0.2, 0}};
        m.drives = {d};
        const MechResult r = run(m, 0.3);
        // out and back: the wheel is left where the other flank stopped pushing it, the play away from the start
        const double lag = -r.samples.back().x[1] * e.normalB / e.backlash;
        CHECK(lag > 0.4 && lag < 0.6);
        double most = 0;
        for (const MechSample& s : r.samples) most = std::max(most, -s.x[1]);
        NEAR(most, (0.2 * e.normalA - e.backlash / 2) / e.normalB, 0.02);
    }
    {   // a worm with a small lead cannot be turned by its wheel; with a big one it can
        std::printf("worms\n");
        for (const double lead : {0.003, 0.04}) {
            Mechanism m;
            m.axes = {turn("worm", 1e-5), turn("wheel", 1e-3)};
            m.axes[1].load = 5;
            WormParams p;
            p.lead = lead;
            MechMesh e;
            bool locks = false;
            CHECK(wormMesh(p, 0, 1, e, &locks, &err));
            CHECK(locks == (lead < 0.01));
            m.meshes = {e};
            const MechResult r = run(m, 0.2);
            CHECK(locks ? std::fabs(r.samples.back().x[1]) < 1e-3 : std::fabs(r.samples.back().x[1]) > 0.1);
            Mechanism w = m;   // and turned by the worm: the wheel goes round by lead / (2 pi R)
            w.axes[1].load = 0;
            w.drives = {drive(0, MechDrive::Speed, 100)};
            w.drives[0].table = {{0, 0}, {0.05, 100}};
            NEAR(run(w, 0.3).samples.back().v[1], 100 * lead / (2 * kPi * p.wormRadius) * p.wormRadius / p.wheelRadius, 2e-3);
        }
    }
    {   // a latch: a bar pushed under a sprung pin over a ramp drops it into a notch, whose steep wall then holds it
        std::printf("latch\n");
        Mechanism m;
        m.axes = {slide("bar", 0.2), slide("pin", 0.02)};
        m.axes[1].min = 0;
        MechSpring s;
        s.name = "pin spring", s.a = 1, s.perA = -1, s.length = 0.02, s.free = 0.03, s.rate = 500, s.damping = 1;
        m.springs = {s};
        MechCam c;
        c.name = "notch", c.a = 0, c.b = 1;
        c.profile = {{-0.03, 0}, {-0.02, 0}, {-0.01, 0.005}, {-0.002, 0.005}, {-0.0019, 0}, {0.0019, 0}, {0.002, 0.005}, {0.02, 0.005}};
        m.cams = {c};
        m.axes[0].x = -0.025, m.axes[0].friction = 0.5, m.axes[0].max = 0;   // (an end stop: else it shoots past the notch)
        MechDrive d = drive(0, MechDrive::Force, 0);
        d.table = {{0, 15}, {0.3, 15}, {0.301, 0}, {0.4, 0}, {0.41, -100}, {0.8, -100}};   // pushed in, let go, pulled at
        m.drives = {d};
        const MechResult r = run(m, 0.8);
        const MechSample& e = r.samples.back();
        CHECK(std::fabs(e.x[0]) < 0.0025 && e.x[1] < 0.001);   // (it is in, and stays)
        NEAR(e.cam[0], 100, 0.1);
        // without the steep wall (a detent: 45 degrees) the same pull takes it out
        m.cams[0].profile = {{-0.03, 0.005}, {-0.005, 0.005}, {0, 0}, {0.005, 0.005}, {0.02, 0.005}};
        m.axes[0].x = 0, m.axes[0].max = kMechFree;
        m.drives[0].table = {{0, 0}, {0.1, 0}, {0.11, -100}};
        CHECK(run(m, 0.2).samples.back().x[0] < -0.02);
        // and a pull under what its spring and slope hold does not
        m.drives[0].table = {{0, 0}, {0.1, 0}, {0.11, -4}};
        CHECK(std::fabs(run(m, 0.3).samples.back().x[0]) < 0.002);
    }
    {   // a ratchet turns one way
        std::printf("ratchet\n");
        Mechanism m;
        m.axes = {turn("wheel", 1e-4), slide("pawl", 0.005)};
        MechSpring s;
        s.name = "pawl spring", s.a = 1, s.perA = -1, s.length = 0.01, s.free = 0.02, s.rate = 300, s.damping = 0.5;
        m.springs = {s};
        MechCam c;
        c.name = "teeth", c.a = 0, c.b = 1, c.radius = 0.02, c.period = 2 * kPi / 12;
        // the pawl rides up a tooth as the wheel turns back... and stands against its face the other way
        c.profile = {{0, 0}, {c.period * 0.98, 0.003}, {c.period, 0}};
        m.cams = {c};
        m.axes[0].viscous = 2e-3;
        m.drives = {drive(0, MechDrive::Force, 0.2)};
        const double free = run(m, 1).samples.back().x[0];
        m.drives = {drive(0, MechDrive::Force, -0.2)};
        const double held = run(m, 1).samples.back().x[0];
        CHECK(free > 5 && held > -c.period);
    }
    {   // a screwed joint: closed it is stiff and the screw feels a share of the load; past separation it gapes
        std::printf("screwed joint\n");
        BoltedJointParams p;   // M6, 8.8, 10 N m
        BoltedJoint j;
        CHECK(boltedJoint(p, j, &err));
        CHECK(j.preload > 7500 && j.preload < 10500);   // (tables: about 9 kN)
        CHECK(j.loadShare > 0.1 && j.loadShare < 0.35 && j.utilisation > 0.6 && j.utilisation < 0.9);
        Mechanism m;
        m.axes = {slide("cover", 1)};
        MechBolt b;
        b.name = "screw", b.a = 0, b.preload = j.preload, b.boltStiffness = j.boltStiffness, b.clampStiffness = j.clampStiffness, b.damping = 0.2, b.yieldLoad = j.yieldLoad;
        m.bolts = {b};
        MechDrive d = drive(0, MechDrive::Force, 0);
        d.table = {{0, 0}, {0.1, j.separation / 2}};
        m.drives = {d};
        MechResult r = run(m, 0.2);
        NEAR(r.samples.back().bolt[0], j.preload + j.loadShare * j.separation / 2, 1e-3);
        CHECK(!r.boltOpened[0]);
        m.drives[0].table = {{0, 0}, {0.1, j.separation * 1.1}};
        r = run(m, 0.2);
        NEAR(r.samples.back().bolt[0], j.separation * 1.1, 1e-3);   // (all of it)
        CHECK(r.boltOpened[0]);
    }
    {   // a coil spring by the book: G d^4 / (8 D^3 n)
        CoilSpring s;
        s.wire = 0.001, s.diameter = 0.008, s.coils = 8, s.free = 0.03, s.material.youngs = 206e9, s.material.poisson = 0.3;
        CoilSpringInfo i;
        CHECK(coilSpring(s, i, &err));
        NEAR(i.rate, 79.23e9 * 1e-12 / (8 * 512e-9 * 8), 1e-3);
        NEAR(coilSpringStress(s, 20), 1.184 * 8 * 20 * 0.008 / (kPi * 1e-9), 1e-2);
    }
    {   // twenty gears in a row, half a second
        std::printf("a train of twenty\n");
        Mechanism m;
        GearPairParams p;
        p.module = 0.001, p.teethA = 24, p.teethB = 24, p.thinning = 5e-5;
        for (int k = 0; k < 20; ++k) {
            m.axes.push_back(turn("gear", 3e-6));
            m.axes.back().friction = 1e-3;
            if (!k) continue;
            MechMesh e;
            CHECK(gearMesh(p, k - 1, k, e, nullptr, &err));
            m.meshes.push_back(e);
        }
        m.drives = {drive(0, MechDrive::Speed, 30)};
        m.drives[0].table = {{0, 0}, {0.2, 30}};
        const MechResult r = run(m, 0.5);
        double w = 0;
        int n = 0;
        for (const MechSample& s : r.samples)
            if (s.t > 0.35) w += s.v[19], ++n;
        NEAR(w / n, -30, 0.02);
    }
    {   // nonsense is refused, not run
        Mechanism m;
        MechResult r;
        CHECK(!simulateMechanism(m, {}, r, &err));
        m.axes = {slide("a", 0)};
        CHECK(!simulateMechanism(m, {}, r, &err));
        m.axes = {slide("a", 1)};
        MechSpring s;
        s.a = 5;
        m.springs = {s};
        CHECK(!simulateMechanism(m, {}, r, &err));
        s.a = 0, s.rate = std::nan("");
        m.springs = {s};
        CHECK(!simulateMechanism(m, {}, r, &err));
    }

    {   // without air: the parabola
        ShotParams p;
        p.projectile.curve = DragCurve::Constant, p.projectile.coefficient = 0;
        p.speed = 50, p.elevation = 45;
        ShotResult r;
        CHECK(simulateShot(p, r, &err) && r.landed);
        NEAR(r.points.back().pos.x, 50 * 50 / 9.80665, 1e-6);
        NEAR(r.apex, 50 * 50 / (4 * 9.80665), 1e-6);
    }
    {   // a falling ball reaches sqrt(2 m g / (rho Cd A))
        ShotParams p;
        p.projectile.curve = DragCurve::Constant, p.projectile.coefficient = 0.47, p.projectile.mass = 0.0027, p.projectile.diameter = 0.04;
        p.speed = 0.001, p.elevation = -90, p.height = 60;
        ShotResult r;
        CHECK(simulateShot(p, r, &err) && r.landed);
        NEAR(r.points.back().speed, std::sqrt(2 * 0.0027 * 9.80665 / (1.225 * 0.47 * kPi / 4 * 0.0016)), 3e-3);
    }
    {   // the air of the standard atmosphere
        const AirState sea = airAt({}, 0), high = airAt({}, 5000);
        NEAR(sea.density, 1.225, 1e-4);
        NEAR(sea.sound, 340.29, 1e-4);
        NEAR(high.density, 0.7364, 1e-3);
        Atmosphere up;
        up.altitude = 5000;
        NEAR(airAt(up, 0).density, high.density, 1e-6);
    }
    {   // the aim that reaches a point does; a tail wind carries further, a side wind to its side; the Earth's turning, north of
        // the equator, to the right
        ShotParams p;
        p.projectile.curve = DragCurve::G1, p.projectile.coefficient = 0.3 * kBallisticLbIn2;
        p.speed = 300, p.height = 1.5;
        double e = 0;
        CHECK(elevationFor(p, 300, 1.5, e, &err));
        p.elevation = e, p.maxRange = 300, p.every = 50;
        ShotResult r;
        CHECK(simulateShot(p, r, &err) && r.points.size() == 7);
        CHECK(std::fabs(r.points.back().pos.z - 1.5) < 1e-4 && std::fabs(r.points[3].pos.x - 150) < 1e-6);
        CHECK(r.points.back().speed < 300);
        p.wind = Vec3(0, 5, 0);
        CHECK(simulateShot(p, r, &err) && r.points.back().pos.y > 0.01);
        p.wind = Vec3(), p.earthTurns = true;
        CHECK(simulateShot(p, r, &err) && r.points.back().pos.y < 0);
        p.speed = 20;
        CHECK(!elevationFor(p, 3000, 0, e, &err));
    }
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
