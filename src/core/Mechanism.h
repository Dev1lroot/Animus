// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus - machines simulated as an engineer would: gears, springs, cams, latches and preloaded screws.
//
// Jolt (Physics.h) is made for worlds: 60 steps a second, single precision, contacts that give way. A gear tooth
// under load bends by micrometres in microseconds, and a latch holds by friction and the shape of its notch. Here the
// parts are what a machine's parts are: each turns about an axis or slides along one, guided by the frame, in double
// precision and SI units (metres, kilograms, seconds, newtons, radians), with real stiffnesses. The integrator is an
// L-stable Rosenbrock method (ROS2) that picks its own steps from its own error estimate, so stiff teeth do not force
// microsecond steps on the whole run.
//
// What it does not do: parts that ride on other moving parts (their bearings are in the frame), bending shafts, heat,
// wear, or stresses beyond the hand formulas named below. It is for sizing and comparing designs; what
// is built from it still needs testing.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace animus {

constexpr double kMechFree = std::numeric_limits<double>::infinity();

struct MechMaterial {
    double youngs = 206e9;    // Pa (steel)
    double poisson = 0.3;
    double shear() const { return youngs / (2 * (1 + poisson)); }
};

// One way a part moves: x is metres along its axis, or radians about it.
struct MechAxis {
    std::string name;
    bool slides = false;
    double inertia = 1;            // kg, or kg m2 about its axis
    double x = 0, v = 0;           // at the start
    double min = -kMechFree, max = kMechFree;   // stops
    double stopStiffness = 0;      // N/m or N m/rad (0: stiff for its inertia)
    double friction = 0;           // N or N m, whatever the speed (bearings, seals)
    double viscous = 0;            // N s/m or N m s/rad
    double load = 0;               // N or N m, always there (a weight)
};

// Elements join axes by number; -1 is the frame. In each, one length depends on the axes: length = at + a x_a + b x_b,
// where `perA` and `perB` are metres of it per unit of the axis (1 for a slide, the lever arm or radius for a turn).
struct MechSpring {
    std::string name;
    int a = -1, b = -1;
    double perA = 1, perB = -1;
    double length = 0;             // with both axes at 0
    double free = 0;               // its length without load (torsion springs: radians, all the same)
    double rate = 0;               // N/m
    double damping = 0;            // N s/m
    double solid = 0;              // coils touch at this length (0: never)
    bool pushOnly = false;         // a compression spring that is not fixed at its ends: it never pulls
};

// Two surfaces of a pair of gears, a worm and its wheel, or a rack: made by the functions below.
struct MechMesh {
    std::string name;
    int a = -1, b = -1;
    double normalA = 0, normalB = 0;   // how fast the teeth close along the line of action, per unit of each axis
    double slideA = 0, slideB = 0;     // how fast they slide on each other
    double stiffness = 0;              // N/m, the mean
    double damping = 0.07;             // share of critical
    double friction = 0.06;            // coefficient, tooth on tooth
    double backlash = 0;               // m, along the line of action
    double contactRatio = 0;           // 1..2: the stiffness changes as one or two pairs carry (0: constant)
    double teethPerUnit = 0;           // tooth engagements per unit of axis a
};

// A follower on a profile: cams, detents, ratchets, latches, wedges. The follower (b) cannot go below height(x_a). What
// holds a latch is what holds a real one: the slope of its wall, friction, and the spring behind it.
struct MechCam {
    std::string name;
    int a = -1, b = -1;                             // the profile's axis, the follower's
    std::vector<std::pair<double, double>> profile; // (x_a, height), x_a rising; beyond its ends the last heights
    double period = 0;                              // repeats every so much of x_a (a ratchet wheel); 0: does not
    double radius = 1;                              // where a turning profile meets the follower, m (a slide: 1)
    double stiffness = 1e8;                         // N/m
    double damping = 0.1;                           // share of critical
    double friction = 0.12;
};

// A screwed joint between two slides (or a slide and the frame): opening = x_a - x_b. The clamped parts only push, the
// screw only pulls; opened further than its preload allows, the parts gape and the screw carries everything.
struct MechBolt {
    std::string name;
    int a = -1, b = -1;
    double preload = 0;            // N
    double boltStiffness = 0, clampStiffness = 0;   // N/m (boltedJoint gives them)
    double damping = 0.02;         // share of critical
    double yieldLoad = 0;          // N (0: not checked)
};

struct MechDrive {
    enum Kind { Force, Speed, Position };
    std::string name;
    int axis = -1;
    Kind kind = Force;
    std::vector<std::pair<double, double>> table;   // (time, N | N m, or speed, or position), time rising; held at its ends
    double limit = 0;              // the most force or torque it has (0: no limit: it goes just as told)
};

struct Mechanism {
    std::vector<MechAxis> axes;
    std::vector<MechSpring> springs;
    std::vector<MechMesh> meshes;
    std::vector<MechCam> cams;
    std::vector<MechBolt> bolts;
    std::vector<MechDrive> drives;
};

struct MechOptions {
    double duration = 1;           // s
    double sample = 1e-3;          // s between the results kept
    double tolerance = 1e-4;       // relative error of a step
    double stick = 1e-5;           // m/s: friction is whole above it. Held by friction, a part creeps slower than this
    double maxStep = 0;            // s (0: the sample time)
    uint64_t maxSteps = 5'000'000; // then it gives up, with what it has
    std::function<bool(double)> progress;   // now and then, the share done; false: stop, with what it has
};

struct MechSample {
    double t = 0;
    std::vector<double> x, v;                             // by axis
    std::vector<double> spring, mesh, cam, bolt, drive;   // forces, by element (mesh: signed along the line of action)
};

struct MechResult {
    std::vector<MechSample> samples;
    // the largest at any step, not only those kept
    std::vector<double> springPeak, meshPeak, camPeak, boltPeak, stopPeak, drivePeak;
    std::vector<bool> boltOpened, boltYielded;
    double driveWork = 0, frictionLoss = 0;   // J
    uint64_t steps = 0, rejected = 0;
    bool complete = false;
};

// False (err says why) for a machine that makes no sense; stopped early, it is true with complete = false.
bool simulateMechanism(const Mechanism& m, const MechOptions& o, MechResult& out, std::string* err = nullptr);

// ---- gears -----------------------------------------------------------------------------------------------------

struct GearPairParams {
    double module = 0.001;          // m, transverse
    int teethA = 20, teethB = 20;   // B: 0 for a rack (axis b then slides)
    double pressureAngle = 20;      // degrees, transverse
    double helixAngle = 0;          // degrees
    double faceWidth = 0.008;       // m, where both have teeth
    double toothDepth = 1;
    double thinning = 0;            // m, off the teeth of both together at the pitch line (GearParams::backlash)
    double centreDistance = 0;      // m, as built (0: the exact one)
    double friction = 0.06;
    bool internal = false;          // B is a ring gear round A
    MechMaterial materialA, materialB;
};
struct GearPairInfo {
    double centreDistance = 0;      // m, the exact one
    double workingAngle = 0;        // degrees: the pressure angle at the distance they are at
    double contactRatio = 0;
    double backlash = 0;            // m, along the line of action; less than none: the teeth jam
    double stiffness = 0;           // N/m, mean (ISO 6336-1's approximation)
    double efficiency = 1;
    double baseA = 0, baseB = 0;    // m, base radii
};
// Turning axes along the same direction; positive x_a then turns B backwards (a ring gear: forwards; a rack: slides it
// towards negative x_b).
bool gearMesh(const GearPairParams& p, int axisA, int axisB, MechMesh& out, GearPairInfo* info = nullptr, std::string* err = nullptr);

// A worm (axis a) and its wheel (axis b): whether the wheel can turn the worm comes from the friction and the lead.
struct WormParams {
    double lead = 0.003;            // m the thread advances per turn (left hand: less than none)
    double wormRadius = 0.01, wheelRadius = 0.03;   // pitch radii, m
    double pressureAngle = 20;      // degrees, normal
    double friction = 0.08;
    double stiffness = 5e7;         // N/m
    double backlash = 0;            // m
};
bool wormMesh(const WormParams& p, int worm, int wheel, MechMesh& out, bool* selfLocking = nullptr, std::string* err = nullptr);
// A lead screw (axis a) and its nut, which slides (axis b).
bool screwMesh(double lead, double pitchRadius, double flankAngle, double friction, double stiffness, double backlash, int screw, int nut,
               MechMesh& out, bool* selfLocking = nullptr, std::string* err = nullptr);

// Tooth stresses for a force along the line of action: bending by Lewis' formula (no stress concentration, no dynamic
// factor: the simulated force has the dynamics in it) for the weaker of the two, contact by Hertz at the pitch point.
struct GearStress {
    double bending = 0, contact = 0;   // Pa
};
GearStress gearStress(const GearPairParams& p, double normalForce);

// ---- springs and screws ----------------------------------------------------------------------------------------

struct CoilSpring {
    double wire = 0.001, diameter = 0.008;   // m: the wire's, the coil's mean
    double coils = 8;                        // active
    double free = 0.03;                      // m
    double density = 7850;                   // kg/m3
    MechMaterial material;
};
struct CoilSpringInfo {
    double rate = 0;          // N/m
    double solid = 0;         // m (ground ends: two more coils)
    double mass = 0;          // kg
    double surge = 0;         // Hz, its own first vibration: keep what drives it well below
    bool buckles = false;     // free length over 4 diameters: guide it
};
bool coilSpring(const CoilSpring& s, CoilSpringInfo& out, std::string* err = nullptr);
double coilSpringStress(const CoilSpring& s, double force);   // Pa, shear, with Wahl's factor

struct BoltedJointParams {
    double diameter = 0.006, pitch = 0.001;   // m: ISO metric (metricSizes)
    double grip = 0.02;                       // m clamped
    double torque = 10;                       // N m
    double frictionThread = 0.12, frictionHead = 0.12;
    double strength = 8.8;                    // property class: 4.6, 8.8, 10.9, 12.9
    MechMaterial bolt, clamped;
};
struct BoltedJoint {
    double preload = 0;                              // N
    double boltStiffness = 0, clampStiffness = 0;    // N/m (clamped: Shigley's 30 degree cone)
    double loadShare = 0;                            // of an outside pull, what the screw feels while closed
    double separation = 0;                           // N outside pull at which the parts gape
    double yieldLoad = 0;                            // N
    double utilisation = 0;                          // preload over yield (0.7 .. 0.9 is usual)
};
bool boltedJoint(const BoltedJointParams& p, BoltedJoint& out, std::string* err = nullptr);

} // namespace animus
