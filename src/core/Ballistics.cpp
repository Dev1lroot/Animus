// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Ballistics.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace animus {

namespace {

constexpr double kG0 = 9.80665, kDryR = 287.05287, kEarth = 7.292115e-5;
using Curve = std::pair<double, double>;

// The standard projectiles' drag coefficients over the Mach number (the public G functions).
constexpr Curve kG1[] = {
    {0, .2629}, {.05, .2558}, {.1, .2487}, {.15, .2413}, {.2, .2344}, {.25, .2278}, {.3, .2214}, {.35, .2155}, {.4, .2104}, {.45, .2061},
    {.5, .2032}, {.55, .2020}, {.6, .2034}, {.7, .2165}, {.725, .2230}, {.75, .2313}, {.775, .2417}, {.8, .2546}, {.825, .2706}, {.85, .2901},
    {.875, .3136}, {.9, .3415}, {.925, .3734}, {.95, .4084}, {.975, .4448}, {1, .4805}, {1.025, .5136}, {1.05, .5427}, {1.075, .5677}, {1.1, .5883},
    {1.125, .6053}, {1.15, .6191}, {1.2, .6393}, {1.25, .6518}, {1.3, .6589}, {1.35, .6621}, {1.4, .6625}, {1.45, .6607}, {1.5, .6573}, {1.55, .6528},
    {1.6, .6474}, {1.65, .6413}, {1.7, .6347}, {1.75, .6280}, {1.8, .6210}, {1.85, .6141}, {1.9, .6072}, {1.95, .6003}, {2, .5934}, {2.05, .5867},
    {2.1, .5804}, {2.15, .5743}, {2.2, .5685}, {2.25, .5630}, {2.3, .5577}, {2.35, .5527}, {2.4, .5481}, {2.45, .5438}, {2.5, .5397}, {2.6, .5325},
    {2.7, .5264}, {2.8, .5211}, {2.9, .5168}, {3, .5133}, {3.1, .5105}, {3.2, .5084}, {3.3, .5067}, {3.4, .5054}, {3.5, .5040}, {3.6, .5030},
    {3.7, .5022}, {3.8, .5016}, {3.9, .5010}, {4, .5006}, {4.2, .4998}, {4.4, .4995}, {4.6, .4992}, {4.8, .4990}, {5, .4988}};
constexpr Curve kG7[] = {
    {0, .1198}, {.05, .1197}, {.1, .1196}, {.15, .1194}, {.2, .1193}, {.25, .1194}, {.3, .1194}, {.35, .1194}, {.4, .1193}, {.45, .1193},
    {.5, .1194}, {.55, .1193}, {.6, .1194}, {.65, .1197}, {.7, .1202}, {.725, .1207}, {.75, .1215}, {.775, .1226}, {.8, .1242}, {.825, .1266},
    {.85, .1306}, {.875, .1368}, {.9, .1464}, {.925, .1660}, {.95, .2054}, {.975, .2993}, {1, .3803}, {1.025, .4015}, {1.05, .4043}, {1.075, .4034},
    {1.1, .4014}, {1.125, .3987}, {1.15, .3955}, {1.2, .3884}, {1.25, .3810}, {1.3, .3732}, {1.35, .3657}, {1.4, .3580}, {1.5, .3440}, {1.55, .3376},
    {1.6, .3315}, {1.65, .3260}, {1.7, .3209}, {1.75, .3160}, {1.8, .3117}, {1.85, .3078}, {1.9, .3042}, {1.95, .3010}, {2, .2980}, {2.05, .2951},
    {2.1, .2922}, {2.15, .2892}, {2.2, .2864}, {2.25, .2835}, {2.3, .2807}, {2.35, .2779}, {2.4, .2752}, {2.45, .2725}, {2.5, .2697}, {2.55, .2670},
    {2.6, .2643}, {2.65, .2615}, {2.7, .2588}, {2.75, .2561}, {2.8, .2533}, {2.85, .2506}, {2.9, .2479}, {2.95, .2451}, {3, .2424}, {3.1, .2368},
    {3.2, .2313}, {3.3, .2258}, {3.4, .2205}, {3.5, .2154}, {3.6, .2106}, {3.7, .2060}, {3.8, .2017}, {3.9, .1975}, {4, .1935}, {4.2, .1861},
    {4.4, .1793}, {4.6, .1730}, {4.8, .1672}, {5, .1618}};

double curveAt(const Curve* t, size_t n, double x) {
    if (x <= t[0].first) return t[0].second;
    if (x >= t[n - 1].first) return t[n - 1].second;
    const Curve* hi = std::upper_bound(t, t + n, x, [](double v, const Curve& p) { return v < p.first; });
    const Curve* lo = hi - 1;
    return lo->second + (hi->second - lo->second) * (x - lo->first) / (hi->first - lo->first);
}

bool fail(std::string* err, const char* why) {
    if (err) *err = why;
    return false;
}

struct Air0 {
    double T, p, lapse, humidity, altitude;   // at the launch point
};
Air0 launchAir(const Atmosphere& a) {
    // (ISA: 15 deg C and 101325 Pa at the sea, 6.5 K colder every kilometre up to 11 km, then none)
    const double h = std::clamp(a.altitude, -500.0, 11000.0), T = 288.15 - 0.0065 * h;
    double p = 101325 * std::pow(T / 288.15, kG0 / (kDryR * 0.0065));
    if (a.altitude > 11000) p *= std::exp(-kG0 * (a.altitude - 11000) / (kDryR * T));
    return {a.temperature > -273 ? a.temperature + 273.15 : T, a.pressure > 0 ? a.pressure : p, 0.0065, std::clamp(a.humidity, 0.0, 1.0), a.altitude};
}
AirState airIn(const Air0& a, double up) {
    // the launch point's air, colder upwards to the 11 km line, then even
    const double toLine = std::max(0.0, 11000 - a.altitude), low = std::clamp(up, -5000.0, toLine), high = std::max(0.0, up - toLine);
    const double T = std::max(150.0, a.T - a.lapse * low);
    double p = a.p * std::pow(T / a.T, kG0 / (kDryR * a.lapse)) * std::exp(-kG0 * high / (kDryR * T));
    const double C = T - 273.15, vapour = std::min(0.05 * p, a.humidity * 610.94 * std::exp(17.625 * C / (C + 243.04)));   // (Magnus)
    return {(p - vapour) / (kDryR * T) + vapour / (461.495 * T), std::sqrt(1.4 * kDryR * T * (1 + 0.16 * vapour / p))};
}

struct State {
    Vec3 r, v;
};
class Flight {
public:
    explicit Flight(const ShotParams& p) : p(p), air(launchAir(p.air)) {
        const double area = kPi / 4 * p.projectile.diameter * p.projectile.diameter;
        const bool standard = p.projectile.curve == DragCurve::G1 || p.projectile.curve == DragCurve::G7;
        // a = rho v^2 Cd A / 2m; a ballistic coefficient is m / (i d^2), so A / m = (pi / 4) / BC with the curve's own Cd
        areaPerMass = standard && p.projectile.coefficient > 0 ? kPi / 4 / p.projectile.coefficient : area / p.projectile.mass;
        if (p.earthTurns) {
            const double la = p.latitude * kPi / 180, az = p.azimuth * kPi / 180;
            // x at the azimuth, y to its left, z up
            spin = Vec3(std::cos(la) * std::cos(az), std::cos(la) * std::sin(az), std::sin(la)) * kEarth;
        }
    }
    Vec3 pull(const State& s) const {
        const Vec3 u = s.v - p.wind;
        const double speed = u.length();
        const AirState a = airIn(air, s.r.z - p.height);
        const double cd = dragCoefficient(p.projectile, speed / a.sound);
        Vec3 g = u * (-0.5 * a.density * speed * cd * areaPerMass) + Vec3(0, 0, -kG0);
        if (p.earthTurns) g += spin.cross(s.v) * -2.0;
        return g;
    }
    State step(const State& s, double h) const {   // (Runge-Kutta 4)
        const Vec3 a1 = pull(s);
        const State s2{s.r + s.v * (h / 2), s.v + a1 * (h / 2)};
        const Vec3 a2 = pull(s2);
        const State s3{s.r + s2.v * (h / 2), s.v + a2 * (h / 2)};
        const Vec3 a3 = pull(s3);
        const State s4{s.r + s3.v * h, s.v + a3 * h};
        const Vec3 a4 = pull(s4);
        return {s.r + (s.v + s2.v * 2 + s3.v * 2 + s4.v) * (h / 6), s.v + (a1 + a2 * 2 + a3 * 2 + a4) * (h / 6)};
    }
    // a step in which the speed changes by under half a percent, and at most 20 ms
    double stepFor(const State& s) const { return std::clamp(0.005 * std::max(1.0, s.v.length()) / (pull(s).length() + 1e-9), 1e-5, 0.02); }
    ShotPoint point(const State& s, double t) const {
        ShotPoint q;
        q.t = t, q.pos = s.r, q.vel = s.v, q.speed = s.v.length();
        q.mach = (s.v - p.wind).length() / airIn(air, s.r.z - p.height).sound;
        q.energy = 0.5 * p.projectile.mass * q.speed * q.speed;
        return q;
    }
    State start() const {
        const double e = p.elevation * kPi / 180;
        return {Vec3(0, 0, p.height), Vec3(std::cos(e), 0, std::sin(e)) * p.speed};
    }

private:
    const ShotParams& p;
    Air0 air;
    double areaPerMass = 0;
    Vec3 spin;
};

bool check(const ShotParams& p, std::string* err) {
    for (double v : {p.projectile.mass, p.projectile.diameter, p.projectile.coefficient, p.air.altitude, p.air.temperature, p.air.pressure, p.air.humidity, p.speed, p.elevation, p.height,
                     p.wind.x, p.wind.y, p.wind.z, p.latitude, p.azimuth, p.maxTime, p.maxRange, p.groundZ, p.every})
        if (!std::isfinite(v)) return fail(err, "a number is missing");
    if (p.projectile.mass <= 0 || p.projectile.diameter <= 0 || p.projectile.coefficient < 0) return fail(err, "mass and diameter: more than 0");
    if (p.speed <= 0 || p.speed > 3000) return fail(err, "speed: up to 3000 m/s");
    if (std::fabs(p.elevation) > 90 || p.maxTime <= 0 || p.maxTime > 3600 || p.maxRange <= 0 || p.every < 0) return fail(err, "elevation: -90 .. 90 degrees; time (up to an hour) and range: more than 0");
    if (p.height < p.groundZ) return fail(err, "it starts under the ground");
    if (p.air.temperature > 80 || (p.air.temperature > -273 && p.air.temperature < -100) || p.air.altitude > 30000 || p.air.pressure < 0) return fail(err, "that is no weather for it");
    if (p.projectile.curve == DragCurve::Table) {
        const auto& t = p.projectile.table;
        if (t.empty() || t.size() > 10000) return fail(err, "drag table: (Mach, Cd) points");
        for (size_t i = 0; i < t.size(); ++i)
            if (!std::isfinite(t[i].first) || !std::isfinite(t[i].second) || t[i].second < 0 || (i && !(t[i].first > t[i - 1].first))) return fail(err, "drag table: Mach rising, Cd 0 or more");
    }
    return true;
}

} // namespace

AirState airAt(const Atmosphere& a, double up) { return airIn(launchAir(a), up); }

double dragCoefficient(const Projectile& p, double mach) {
    switch (p.curve) {
    case DragCurve::G1: return curveAt(kG1, std::size(kG1), mach);
    case DragCurve::G7: return curveAt(kG7, std::size(kG7), mach);
    case DragCurve::Constant: return p.coefficient;
    case DragCurve::Table: return p.table.empty() ? 0 : curveAt(p.table.data(), p.table.size(), mach);
    }
    return 0;
}

bool simulateShot(const ShotParams& p, ShotResult& out, std::string* err) {
    out = ShotResult();
    if (!check(p, err)) return false;
    if (p.every > 0 && p.maxRange / p.every > 100000) return fail(err, "too many points: keep them further apart");
    const Flight f(p);
    State s = f.start();
    double t = 0, mark = p.every;
    out.points.push_back(f.point(s, 0));
    out.apex = s.r.z;
    // part way through a step, where `g` passes zero (it is nearly straight within one)
    auto part = [&](const State& a, double h, auto g) {
        double lo = 0, hi = h;
        for (int i = 0; i < 40; ++i) (g(f.step(a, (lo + hi) / 2)) ? hi : lo) = (lo + hi) / 2;
        return hi;
    };
    std::vector<ShotPoint> all;
    while (t < p.maxTime) {
        const double h = std::min(f.stepFor(s), p.maxTime - t);
        const State b = f.step(s, h);
        if (s.v.z > 0 && b.v.z <= 0) out.apex = std::max(out.apex, f.step(s, part(s, h, [](const State& q) { return q.v.z <= 0; })).r.z);
        out.apex = std::max(out.apex, b.r.z);
        const bool lands = b.r.z <= p.groundZ && b.v.z < 0, far = b.r.x >= p.maxRange;
        double end = h;
        if (lands) end = part(s, h, [&](const State& q) { return q.r.z <= p.groundZ && q.v.z < 0; });
        if (far) end = std::min(end, part(s, h, [&](const State& q) { return q.r.x >= p.maxRange; }));
        const State e = end < h ? f.step(s, end) : b;
        while (p.every > 0 && mark <= e.r.x && mark < p.maxRange) {
            const double at = part(s, end, [&](const State& q) { return q.r.x >= mark; });
            out.points.push_back(f.point(f.step(s, at), t + at));
            mark += p.every;
        }
        s = e, t += end;
        if (lands || far) {
            out.landed = lands;
            break;
        }
        if (p.every <= 0) all.push_back(f.point(s, t));
    }
    for (size_t i = 0, n = all.size(), gap = std::max<size_t>(1, n / 200); i < n; i += gap) out.points.push_back(all[i]);
    if (out.points.back().t < t) out.points.push_back(f.point(s, t));
    return true;
}

bool elevationFor(const ShotParams& given, double range, double z, double& degrees, std::string* err) {
    ShotParams p = given;
    if (!check(p, err)) return false;
    if (!(range > 0) || !std::isfinite(z)) return fail(err, "range: more than 0");
    // how high it passes the range (far below: it falls short)
    auto heightAt = [&](double e) {
        p.elevation = e;
        const Flight f(p);
        State s = f.start();
        for (double t = 0; t < p.maxTime;) {
            const double h = f.stepFor(s);
            const State b = f.step(s, h);
            if (b.r.x >= range) {
                double lo = 0, hi = h;
                for (int i = 0; i < 40; ++i) (f.step(s, (lo + hi) / 2).r.x >= range ? hi : lo) = (lo + hi) / 2;
                return f.step(s, hi).r.z;
            }
            if (b.v.z < 0 && b.r.z < z - 2 * range - 1000) break;
            s = b, t += h;
        }
        return -1e18;
    };
    // up from straight at it: the first elevation that passes over is the lower one
    double lo = std::max(-89.0, std::atan2(z - p.height, range) * 180 / kPi - 1), hi = lo;
    if (heightAt(lo) >= z) return fail(err, "it passes over whatever the aim");
    for (;;) {
        hi = std::min(89.0, lo + 1);
        if (heightAt(hi) >= z) break;
        if (hi >= 89) return fail(err, "it does not reach that far");
        lo = hi;
    }
    for (int i = 0; i < 50; ++i) (heightAt((lo + hi) / 2) >= z ? hi : lo) = (lo + hi) / 2;
    degrees = hi;
    return true;
}

} // namespace animus
