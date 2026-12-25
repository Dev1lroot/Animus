// SPDX-License-Identifier: AGPL-3.0-or-later
// Animus - external ballistics: the path of a thrown or launched body through the air, as a point with drag.
//
// Drag comes from a coefficient over the Mach number: the standard G1 or G7 curve scaled by a ballistic coefficient, a
// constant (a ball, a drone's parcel), or a table of one's own. Air after the ISA standard atmosphere, corrected for
// the weather given; wind; gravity; the Earth's turning if a latitude is given. A point has no attitude: no spin
// drift, no tumbling, no lift. SI units; x along the ground towards the target, y to the left, z up.
#pragma once

#include "Math.h"

#include <string>
#include <utility>
#include <vector>

namespace animus {

enum class DragCurve { G1, G7, Constant, Table };

struct Projectile {
    double mass = 0.01;            // kg
    double diameter = 0.008;       // m
    DragCurve curve = DragCurve::G1;
    double coefficient = 0;        // G1, G7: ballistic coefficient, kg/m2 (0: form factor 1); Constant: its Cd
    std::vector<std::pair<double, double>> table;   // Table: (Mach, Cd), rising
};
constexpr double kBallisticLbIn2 = 703.0696;        // kg/m2 in the lb/in2 that G1 and G7 coefficients are quoted in

struct Atmosphere {
    double altitude = 0;           // m, of the launch point above the sea
    double temperature = -1000;    // deg C there (-1000: ISA's)
    double pressure = 0;           // Pa there (0: ISA's)
    double humidity = 0;           // 0..1
};
struct AirState {
    double density = 0, sound = 0; // kg/m3, m/s
};
AirState airAt(const Atmosphere& a, double heightAboveLaunch);

struct ShotParams {
    Projectile projectile;
    Atmosphere air;
    double speed = 100;            // m/s at the start
    double elevation = 0;          // degrees above level
    double height = 0;             // m, the start above the ground (z = 0)
    Vec3 wind;                     // m/s, where it blows to
    bool earthTurns = false;
    double latitude = 45, azimuth = 0;   // degrees; azimuth clockwise from north
    double maxTime = 120, maxRange = 1e5;
    double groundZ = 0;            // it stops here, on its way down
    double every = 0;              // m of range between points kept (0: about 200 of them, evenly in time)
};
struct ShotPoint {
    double t = 0;
    Vec3 pos, vel;
    double speed = 0, mach = 0, energy = 0;   // m/s, -, J
};
struct ShotResult {
    std::vector<ShotPoint> points;            // the last is where it ended
    double apex = 0;                          // m, its highest z
    bool landed = false;
};
double dragCoefficient(const Projectile& p, double mach);
bool simulateShot(const ShotParams& p, ShotResult& out, std::string* err = nullptr);
// The (lower) elevation, degrees, at which it passes the point `range` away at height z. False: it does not reach it.
bool elevationFor(const ShotParams& p, double range, double z, double& degrees, std::string* err = nullptr);

} // namespace animus
