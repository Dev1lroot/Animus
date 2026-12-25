// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Mechanism.h"

#include "Math.h"

#include <algorithm>
#include <cmath>

namespace animus {

namespace {

constexpr size_t kMaxAxes = 256, kMaxElements = 4096, kMaxPoints = 65536, kMaxSamples = 1'000'000;

bool fail(std::string* err, const std::string& why) {
    if (err) *err = why;
    return false;
}

double tableAt(const std::vector<std::pair<double, double>>& t, double x) {
    if (t.empty()) return 0;
    if (x <= t.front().first) return t.front().second;
    if (x >= t.back().first) return t.back().second;
    const auto hi = std::upper_bound(t.begin(), t.end(), x, [](double v, const auto& p) { return v < p.first; });
    const auto lo = hi - 1;
    return lo->second + (hi->second - lo->second) * (x - lo->first) / (hi->first - lo->first);
}

double effectiveInertia(const Mechanism& m, int a, int b, double na, double nb) {
    double w = 0;
    if (a >= 0) w += na * na / m.axes[a].inertia;
    if (b >= 0) w += nb * nb / m.axes[b].inertia;
    return w > 0 ? 1 / w : 0;
}

// The forces on every axis, and how they change with the positions (K) and speeds (C).
class System {
public:
    System(const Mechanism& m, const MechOptions& o) : m(m), o(o), n(m.axes.size()), f(n), K(n * n), C(n * n), told(n, -1), size(n), dt(n) {
        for (const MechAxis& a : m.axes) {
            // (a stop: a 1 kHz bounce of the part on it, unless it says)
            const double w = 2 * kPi * 1000;
            stopK.push_back(a.stopStiffness > 0 ? a.stopStiffness : a.inertia * w * w);
        }
        auto damp = [&](int a, int b, double na, double nb, double k, double share) { return 2 * share * std::sqrt(k * effectiveInertia(m, a, b, na, nb)); };
        for (const MechMesh& e : m.meshes) meshC.push_back(damp(e.a, e.b, e.normalA, e.normalB, e.stiffness, e.damping));
        for (const MechCam& e : m.cams) camC.push_back(damp(e.a, e.b, 0, 1, e.stiffness, e.damping) + damp(e.a, e.b, 1 / e.radius, 0, e.stiffness, e.damping));
        for (const MechBolt& e : m.bolts) boltC.push_back(damp(e.a, e.b, 1, -1, e.boltStiffness + e.clampStiffness, e.damping));
        for (const MechDrive& e : m.drives) {
            // One with no limit goes just as told: the axis is where the table says, and the force follows from what
            // that takes. A motor that can stall gives all it has 1% under its speed, or 200 Hz soft at a position.
            const double w = 2 * kPi * 200, I = m.axes[size_t(e.axis)].inertia;
            double k = 0, c = 0, top = 0, sum = m.axes[size_t(e.axis)].x;
            for (const auto& q : e.table) top = std::max(top, std::fabs(q.second));
            if (e.kind == MechDrive::Speed) c = top > 0 ? e.limit / (0.01 * top) : 2 * I * w;
            if (e.kind == MechDrive::Position) k = I * w * w, c = 2 * I * w;
            driveK.push_back(k), driveC.push_back(c);
            if (isTold(e)) told[size_t(e.axis)] = int(driveK.size()) - 1;
            // where a speed has taken it by each of the table's times
            std::vector<double> went;
            if (!e.table.empty()) sum += e.table[0].second * e.table[0].first;
            for (size_t i = 0; i < e.table.size(); ++i) {
                if (i) sum += (e.table[i].second + e.table[i - 1].second) / 2 * (e.table[i].first - e.table[i - 1].first);
                went.push_back(sum);
            }
            driveWent.push_back(std::move(went));
        }
        spring.resize(m.springs.size()), mesh.resize(m.meshes.size()), cam.resize(m.cams.size()), bolt.resize(m.bolts.size());
        drive.resize(m.drives.size()), stop.resize(n);
    }

    const Mechanism& m;
    const MechOptions& o;
    const size_t n;
    std::vector<double> f, K, C;
    std::vector<double> spring, mesh, cam, bolt, drive, stop;   // each element's force, as last worked out
    double lossPower = 0, drivePower = 0;

    void eval(double t, const std::vector<double>& x, const std::vector<double>& v, bool jacobian) {
        jac = jacobian;
        std::fill(f.begin(), f.end(), 0.0);
        std::fill(size.begin(), size.end(), 0.0);
        if (jac) std::fill(K.begin(), K.end(), 0.0), std::fill(C.begin(), C.end(), 0.0), std::fill(dt.begin(), dt.end(), 0.0);
        lossPower = drivePower = 0;
        auto at = [](const std::vector<double>& s, int i) { return i >= 0 ? s[size_t(i)] : 0.0; };

        for (size_t i = 0; i < n; ++i) {
            const MechAxis& a = m.axes[i];
            f[i] += a.load - a.viscous * v[i];
            lossPower += a.viscous * v[i] * v[i];
            if (jac) C[i * n + i] -= a.viscous;
            if (a.friction > 0) rub(int(i), -1, 1, 0, v[i], a.friction, 0, 0, 0, 0, 0);
            stop[i] = 0;
            const double under = a.min - x[i], over = x[i] - a.max;
            const double c = 0.2 * std::sqrt(stopK[i] * a.inertia);
            if (under > 0) stop[i] = push(int(i), -1, 1, 0, under, v[i], stopK[i], c);
            else if (over > 0) stop[i] = push(int(i), -1, -1, 0, over, -v[i], stopK[i], c);
        }
        for (size_t i = 0; i < m.springs.size(); ++i) {
            const MechSpring& e = m.springs[i];
            const double len = e.length + e.perA * at(x, e.a) + e.perB * at(x, e.b), dl = e.perA * at(v, e.a) + e.perB * at(v, e.b);
            double k = e.rate, c = e.damping, F = e.rate * (e.free - len) - c * dl;
            if (e.pushOnly && (len >= e.free || F <= 0)) F = 0, k = 0, c = 0;
            if (e.solid > 0 && len < e.solid) k += 100 * e.rate, F += 100 * e.rate * (e.solid - len);
            lossPower += c * dl * dl;
            apply(e.a, e.b, e.perA, e.perB, F, -k, -c);
            spring[i] = F;
        }
        for (size_t i = 0; i < m.meshes.size(); ++i) {
            const MechMesh& e = m.meshes[i];
            // d: teeth pressed together (more than half the play one way or the other). The force opposes d.
            const double d = e.normalA * at(x, e.a) + e.normalB * at(x, e.b), dd = e.normalA * at(v, e.a) + e.normalB * at(v, e.b);
            const double half = e.backlash / 2, side = d >= 0 ? 1 : -1, pen = std::fabs(d) - half;
            mesh[i] = 0;
            if (pen <= 0) continue;
            const double k = e.stiffness * pairs(e, at(x, e.a));
            const double N = push(e.a, e.b, -side * e.normalA, -side * e.normalB, pen, -side * dd, k, meshC[i]);
            mesh[i] = side * N;
            const double vs = e.slideA * at(v, e.a) + e.slideB * at(v, e.b);
            if (N > 0) rub(e.a, e.b, e.slideA, e.slideB, vs, e.friction * N, e.friction, -side * e.normalA, -side * e.normalB, k, meshC[i]);
        }
        for (size_t i = 0; i < m.cams.size(); ++i) {
            const MechCam& e = m.cams[i];
            cam[i] = 0;
            double xa = at(x, e.a);
            if (e.period > 0) {
                xa = std::fmod(xa - e.profile.front().first, e.period);
                xa += e.profile.front().first + (xa < 0 ? e.period : 0);
            }
            camContact(e, i, xa, at(x, e.b), at(v, e.a), at(v, e.b));
        }
        for (size_t i = 0; i < m.bolts.size(); ++i) {
            const MechBolt& e = m.bolts[i];
            const double open = at(x, e.a) - at(x, e.b), dopen = at(v, e.a) - at(v, e.b);
            const bool gapes = open * e.clampStiffness >= e.preload;
            const double clamp = gapes ? 0 : e.preload - e.clampStiffness * open;       // what is left of the clamping
            const double pull = std::max(0.0, e.preload + e.boltStiffness * open);      // the screw
            apply(e.a, e.b, 1, -1, clamp - pull - boltC[i] * dopen, -(gapes ? 0 : e.clampStiffness) - (pull > 0 ? e.boltStiffness : 0), -boltC[i]);
            lossPower += boltC[i] * dopen * dopen;
            bolt[i] = pull;
        }
        for (size_t i = 0; i < m.drives.size(); ++i) {
            const MechDrive& e = m.drives[i];
            const double want = tableAt(e.table, t), xi = x[size_t(e.axis)], vi = v[size_t(e.axis)];
            double F = want, k = 0, c = 0, Ft = rateAt(e.table, t);   // (Ft: how it changes with time alone)
            if (isTold(e)) continue;
            if (e.kind == MechDrive::Speed) c = driveC[i], F = c * (want - vi), Ft *= c;
            if (e.kind == MechDrive::Position) k = driveK[i], c = driveC[i], F = k * (want - xi) + c * (Ft - vi), Ft *= k;
            if (e.limit > 0 && std::fabs(F) > e.limit) F = std::copysign(e.limit, F), k = c = Ft = 0;
            apply(e.axis, -1, 1, 0, F, -k, -c);
            if (jac) dt[size_t(e.axis)] += Ft;
            drive[i] = F;
            drivePower += F * vi;
        }
        for (size_t i = 0; i < n; ++i)
            if (told[i] >= 0) {
                const MechDrive& e = m.drives[size_t(told[i])];
                const double F = (e.kind == MechDrive::Speed ? m.axes[i].inertia * rateAt(e.table, t) : 0) - f[i];
                drive[size_t(told[i])] = F;
                drivePower -= f[i] * v[i];   // (what its own speeding up takes: added exactly, by who steps)
            }
    }
    static bool isTold(const MechDrive& e) { return e.kind != MechDrive::Force && !(e.limit > 0); }
    std::vector<int> told;     // by axis: the drive that says where it is, or -1
    std::vector<double> size;  // by axis: how large the forces on it are, whichever way
    std::vector<double> dt;    // by axis: how the force changes with time alone
    double toldX(size_t axis, double t) const {
        const size_t i = size_t(told[axis]);
        return m.drives[i].kind == MechDrive::Speed ? whereAt(i, t) : tableAt(m.drives[i].table, t);
    }
    double toldV(size_t axis, double t) const {
        const MechDrive& e = m.drives[size_t(told[axis])];
        return e.kind == MechDrive::Speed ? tableAt(e.table, t) : rateAt(e.table, t);
    }

private:
    bool jac = false;
    std::vector<double> stopK, meshC, camC, boltC, driveK, driveC;
    std::vector<std::vector<double>> driveWent;

    static double rateAt(const std::vector<std::pair<double, double>>& p, double t) {
        const auto hi = std::upper_bound(p.begin(), p.end(), t, [](double v, const auto& q) { return v < q.first; });
        return hi == p.begin() || hi == p.end() ? 0 : (hi->second - (hi - 1)->second) / (hi->first - (hi - 1)->first);
    }
    double whereAt(size_t i, double t) const {   // (a speed drive: where it should be)
        const auto& p = m.drives[i].table;
        const auto hi = std::upper_bound(p.begin(), p.end(), t, [](double v, const auto& q) { return v < q.first; });
        if (hi == p.begin()) return driveWent[i][0] - p[0].second * (p[0].first - t);
        const auto lo = hi - 1;
        return driveWent[i][size_t(lo - p.begin())] + (lo->second + tableAt(p, t)) / 2 * (t - lo->first);
    }

    // A force F along a direction (na, nb) of the axes, changing by dk and dc as they move along it.
    void apply(int a, int b, double na, double nb, double F, double dk, double dc) {
        if (a >= 0) f[size_t(a)] += na * F, size[size_t(a)] += std::fabs(na * F);
        if (b >= 0) f[size_t(b)] += nb * F, size[size_t(b)] += std::fabs(nb * F);
        if (jac) outer(a, b, na, nb, na, nb, dk, dc);
    }
    void outer(int a, int b, double fa, double fb, double na, double nb, double dk, double dc) {
        const int id[2] = {a, b};
        const double fs[2] = {fa, fb}, ns[2] = {na, nb};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                if (id[i] >= 0 && id[j] >= 0) {
                    const size_t at = size_t(id[i]) * n + size_t(id[j]);
                    K[at] += fs[i] * ns[j] * dk;
                    C[at] += fs[i] * ns[j] * dc;
                }
    }
    // A surface pushed in by `pen`, along (na, nb) which takes it out again at speed dn. It only pushes.
    double push(int a, int b, double na, double nb, double pen, double dn, double k, double c) {
        // (the damping fades in over the first micrometre of a slide's scale: no jump at touch)
        const double fade = std::min(1.0, pen * k / (std::fabs(c * dn) + 1e-12));
        const double N = k * pen - c * fade * dn;
        if (N <= 0) return 0;
        lossPower += c * fade * dn * dn;
        apply(a, b, na, nb, N, -k, -c * fade);
        return N;
    }
    // Friction of at most `most` against sliding at vs along (sa, sb); it grows with a normal force that has the
    // stiffness k and damping c along (na, nb), mu of it.
    void rub(int a, int b, double sa, double sb, double vs, double most, double mu, double na, double nb, double k, double c) {
        const double th = std::tanh(vs / o.stick);
        // (its slope: the chord from standstill, not the tangent, which is flat while sliding: a step would then shoot
        // through zero speed and back, and a part held by friction would shiver. ROS2 stays second order with any slope.)
        apply(a, b, sa, sb, -most * th, 0, std::fabs(vs) > 1e-3 * o.stick ? -most * th / vs : -most / o.stick);
        if (jac && mu > 0) outer(a, b, -mu * th * sa, -mu * th * sb, na, nb, -k, -c);
        lossPower += most * th * vs;
    }
    // One or two pairs of teeth carrying, as they go through the mesh: the mean is 1 (ISO 6336-1's mean stiffness).
    static double pairs(const MechMesh& e, double xa) {
        if (e.contactRatio <= 1 || e.contactRatio >= 2 || e.teethPerUnit == 0) return 1;
        const double both = e.contactRatio - 1, single = 1 / (1 + 0.75 * both), edge = std::min(0.04, 0.4 * std::min(both, 1 - both));
        double p = xa * e.teethPerUnit;
        p -= std::floor(p);
        auto smooth = [&](double s) { return s <= -edge ? 0.0 : s >= edge ? 1.0 : 0.5 + 0.5 * std::sin(kPi / 2 * s / edge); };
        // two pairs while p is within `both` of the pitch, centred on a half
        const double two = smooth(both / 2 - std::fabs(p - 0.5));
        return single * (1 + 0.75 * two);
    }
    void camContact(const MechCam& e, size_t i, double xa, double xb, double va, double vb) {
        const auto& P = e.profile;
        // The point against the segments near it. In an inner corner (a notch's floor and wall) both hold it, so each
        // reaches a little past such a corner; at an outer corner only the one it is over does.
        const double reach = 1e-4 / e.radius;
        auto one = [&](double x0, double h0, double x1, double h1) {
            const double slope = (h1 - h0) / (x1 - x0) / e.radius, L = std::sqrt(1 + slope * slope);
            const double pen = (h0 + (xa - x0) * slope * e.radius - xb) / L;
            if (pen <= 0) return;
            const double na = -slope / L * e.radius, nb = 1 / L, sa = e.radius / L, sb = slope / L;
            const double N = push(e.a, e.b, na, nb, pen, na * va + nb * vb, e.stiffness, camC[i]);
            if (N > 0) rub(e.a, e.b, sa, sb, sa * va + sb * vb, e.friction * N, e.friction, na, nb, e.stiffness, camC[i]);
            cam[i] += N;
        };
        if (P.size() == 1 || (e.period <= 0 && xa <= P.front().first - reach)) return one(xa - 1, P.front().second, xa + 1, P.front().second);
        if (e.period <= 0 && xa >= P.back().first + reach) return one(xa - 1, P.back().second, xa + 1, P.back().second);
        auto slopeOf = [&](long s) {   // (segment s; beyond the ends: flat, or round again)
            const long n = long(P.size()) - 1;
            if (s < 0 || s >= n) {
                if (e.period <= 0) return 0.0;
                s = (s % n + n) % n;
            }
            return (P[size_t(s) + 1].second - P[size_t(s)].second) / (P[size_t(s) + 1].first - P[size_t(s)].first);
        };
        const long count = long(P.size()) - 1;
        const long mid = std::clamp(long(std::upper_bound(P.begin(), P.end(), xa, [](double v, const auto& p) { return v < p.first; }) - P.begin()) - 1, 0L, count - 1);
        for (long s = mid - 1; s <= mid + 1; ++s) {
            double shift = 0;
            long q = s;
            if (q < 0 || q >= count) {
                if (e.period <= 0) {   // the flat before or after
                    const auto& end = q < 0 ? P.front() : P.back();
                    const bool inner = q < 0 ? slopeOf(0) > 0 : slopeOf(count - 1) < 0;
                    if (q < 0 ? xa < end.first + (inner ? reach : 0) : xa >= end.first - (inner ? reach : 0)) one(end.first - 1, end.second, end.first + 1, end.second);
                    continue;
                }
                shift = q < 0 ? -e.period : e.period;
                q = q < 0 ? count - 1 : 0;
            }
            const auto &p0 = P[size_t(q)], &p1 = P[size_t(q) + 1];
            const double x0 = p0.first + shift, x1 = p1.first + shift, sl = slopeOf(q);
            const double before = slopeOf(q - 1) < sl ? reach : 0, after = slopeOf(q + 1) > sl ? reach : 0;   // (inner corners)
            if (xa >= x0 - before && (xa < x1 + after)) one(x0, p0.second, x1, p1.second);
        }
    }
};

// A x = b, A row by row (destroyed), with row swaps. Several right sides in turn: factor once.
class Lu {
public:
    explicit Lu(size_t n) : A(n * n), n(n), piv(n) {}
    std::vector<double> A;
    bool factor() {
        for (size_t k = 0; k < n; ++k) {
            size_t p = k;
            for (size_t i = k + 1; i < n; ++i)
                if (std::fabs(A[i * n + k]) > std::fabs(A[p * n + k])) p = i;
            piv[k] = p;
            if (!(std::fabs(A[p * n + k]) > 1e-300)) return false;
            if (p != k) std::swap_ranges(A.begin() + long(k * n), A.begin() + long(k * n + n), A.begin() + long(p * n));
            for (size_t i = k + 1; i < n; ++i) {
                double& l = A[i * n + k];
                if (l == 0) continue;   // (most axes meet only a few others)
                l /= A[k * n + k];
                for (size_t j = k + 1; j < n; ++j) A[i * n + j] -= l * A[k * n + j];
            }
        }
        return true;
    }
    void solve(std::vector<double>& b) const {
        for (size_t k = 0; k < n; ++k)
            if (piv[k] != k) std::swap(b[k], b[piv[k]]);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < i; ++j) b[i] -= A[i * n + j] * b[j];
        for (size_t i = n; i-- > 0;) {
            for (size_t j = i + 1; j < n; ++j) b[i] -= A[i * n + j] * b[j];
            b[i] /= A[i * n + i];
        }
    }

private:
    size_t n;
    std::vector<size_t> piv;
};

template <class T> bool finite(std::initializer_list<T> v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x) && std::fabs(x) < 1e30; });
}

bool checkMechanism(const Mechanism& m, const MechOptions& o, std::string* err) {
    const int n = int(m.axes.size());
    if (m.axes.empty()) return fail(err, "nothing moves: give at least one axis");
    if (m.axes.size() > kMaxAxes) return fail(err, "too many axes");
    if (m.springs.size() + m.meshes.size() + m.cams.size() + m.bolts.size() + m.drives.size() > kMaxElements) return fail(err, "too many elements");
    if (!finite({o.duration, o.sample, o.tolerance, o.stick, o.maxStep}) || o.duration <= 0 || o.sample <= 0 || o.stick <= 0 || o.maxStep < 0)
        return fail(err, "duration, sample and stick: more than 0");
    if (o.tolerance < 1e-10 || o.tolerance > 0.1) return fail(err, "tolerance: 1e-10 .. 0.1");
    if (o.duration / o.sample > double(kMaxSamples)) return fail(err, "too many samples: a longer sample time, or a shorter run");
    for (const MechAxis& a : m.axes) {
        if (!finite({a.inertia, a.x, a.v, a.stopStiffness, a.friction, a.viscous, a.load}) || std::isnan(a.min) || std::isnan(a.max)) return fail(err, a.name + ": a number is missing or too big");
        if (a.inertia <= 0) return fail(err, a.name + ": its mass or inertia must be more than 0");
        if (a.min > a.max || a.friction < 0 || a.viscous < 0 || a.stopStiffness < 0) return fail(err, a.name + ": min over max, or something less than 0");
    }
    auto pair = [&](const std::string& name, int a, int b) {
        if (a < -1 || a >= n || b < -1 || b >= n || a == b) return fail(err, name + ": it joins two different axes (or one and the frame, -1)");
        return true;
    };
    size_t points = 0;
    auto table = [&](const std::string& name, const std::vector<std::pair<double, double>>& t) {
        points += t.size();
        if (t.empty() || points > kMaxPoints) return fail(err, name + ": no points, or too many");
        for (size_t i = 0; i < t.size(); ++i)
            if (!finite({t[i].first, t[i].second}) || (i && !(t[i].first > t[i - 1].first))) return fail(err, name + ": its points must go up, each after the one before");
        return true;
    };
    for (const MechSpring& e : m.springs) {
        if (!pair(e.name, e.a, e.b)) return false;
        if (!finite({e.perA, e.perB, e.length, e.free, e.rate, e.damping, e.solid}) || e.rate < 0 || e.damping < 0) return fail(err, e.name + ": rate and damping: 0 or more");
    }
    for (const MechMesh& e : m.meshes) {
        if (!pair(e.name, e.a, e.b)) return false;
        if (!finite({e.normalA, e.normalB, e.slideA, e.slideB, e.stiffness, e.damping, e.friction, e.backlash, e.contactRatio, e.teethPerUnit}) || e.stiffness <= 0 || e.damping < 0 ||
            e.friction < 0 || e.backlash < 0)
            return fail(err, e.name + ": stiffness more than 0; damping, friction and backlash 0 or more");
    }
    for (const MechCam& e : m.cams) {
        if (!pair(e.name, e.a, e.b) || !table(e.name, e.profile)) return false;
        if (!finite({e.period, e.radius, e.stiffness, e.damping, e.friction}) || e.radius <= 0 || e.stiffness <= 0 || e.damping < 0 || e.friction < 0 || e.period < 0)
            return fail(err, e.name + ": radius and stiffness more than 0; the rest 0 or more");
        if (e.period > 0) {
            const auto &p0 = e.profile.front(), &p1 = e.profile.back();
            if (e.profile.size() < 2 || std::fabs(p1.first - p0.first - e.period) > 1e-9 * e.period || std::fabs(p1.second - p0.second) > 1e-9)
                return fail(err, e.name + ": a repeating profile covers one period and ends as high as it began");
        }
    }
    for (const MechBolt& e : m.bolts) {
        if (!pair(e.name, e.a, e.b)) return false;
        if (!finite({e.preload, e.boltStiffness, e.clampStiffness, e.damping, e.yieldLoad}) || e.preload < 0 || e.boltStiffness <= 0 || e.clampStiffness <= 0 || e.damping < 0)
            return fail(err, e.name + ": stiffnesses more than 0, preload 0 or more");
        for (int a : {e.a, e.b})
            if (a >= 0 && !m.axes[size_t(a)].slides) return fail(err, e.name + ": a screwed joint is between slides");
    }
    for (const MechDrive& e : m.drives) {
        if (e.axis < 0 || e.axis >= n) return fail(err, e.name + ": no such axis");
        if (e.kind != MechDrive::Force && std::count_if(m.drives.begin(), m.drives.end(), [&](const MechDrive& o) { return o.axis == e.axis && o.kind != MechDrive::Force; }) > 1)
            return fail(err, e.name + ": its axis is told where to go twice");
        if (!table(e.name, e.table)) return false;
        if (!finite({e.limit}) || e.limit < 0) return fail(err, e.name + ": limit: 0 or more");
    }
    return true;
}

double rad(double degrees) { return degrees * kPi / 180; }
double involute(double a) { return std::tan(a) - a; }

} // namespace

bool simulateMechanism(const Mechanism& m, const MechOptions& o, MechResult& out, std::string* err) {
    out = MechResult();
    if (!checkMechanism(m, o, err)) return false;
    const size_t n = m.axes.size();
    System s(m, o);
    Lu lu(n);
    std::vector<double> x(n), v(n), k1x(n), k1v(n), k2x(n), k2v(n), x2(n), v2(n), f0(n);
    std::vector<double> corners;   // (times a table turns: a step ends there)
    for (const MechDrive& e : m.drives)
        for (const auto& q : e.table)
            if (q.first > 0) corners.push_back(q.first);
    std::sort(corners.begin(), corners.end());
    size_t corner = 0;
    std::vector<double> largest(n);   // by axis: the largest forces on it so far
    std::vector<char> tight(n);    // axes whose motor turns a small error of speed into much torque
    for (const MechDrive& e : m.drives)
        if (e.limit > 0) tight[size_t(e.axis)] = 1;
    for (size_t i = 0; i < n; ++i) {
        x[i] = m.axes[i].x, v[i] = m.axes[i].v;
        if (s.told[i] >= 0) x[i] = s.toldX(i, 0), v[i] = s.toldV(i, 0);
    }
    out.springPeak.resize(m.springs.size()), out.meshPeak.resize(m.meshes.size()), out.camPeak.resize(m.cams.size());
    out.boltPeak.resize(m.bolts.size()), out.drivePeak.resize(m.drives.size()), out.stopPeak.resize(n);
    out.boltOpened.resize(m.bolts.size()), out.boltYielded.resize(m.bolts.size());

    auto peaks = [&] {
        auto top = [](std::vector<double>& p, const std::vector<double>& f) {
            for (size_t i = 0; i < p.size(); ++i) p[i] = std::max(p[i], std::fabs(f[i]));
        };
        top(out.springPeak, s.spring), top(out.meshPeak, s.mesh), top(out.camPeak, s.cam), top(out.boltPeak, s.bolt);
        top(out.stopPeak, s.stop), top(out.drivePeak, s.drive);
        for (size_t i = 0; i < m.bolts.size(); ++i) {
            const MechBolt& b = m.bolts[i];
            const double open = (b.a >= 0 ? x[size_t(b.a)] : 0) - (b.b >= 0 ? x[size_t(b.b)] : 0);
            if (open * b.clampStiffness >= b.preload && open > 0) out.boltOpened[i] = true;
            if (b.yieldLoad > 0 && s.bolt[i] > b.yieldLoad) out.boltYielded[i] = true;
        }
    };
    auto keep = [&](double t) { out.samples.push_back({t, x, v, s.spring, s.mesh, s.cam, s.bolt, s.drive}); };

    const double g = 1 - std::sqrt(0.5);   // ROS2's gamma: L-stable, the smaller error
    const double most = o.maxStep > 0 ? std::min(o.maxStep, o.sample) : o.sample, least = 1e-10;
    double t = 0, h = std::min(most, 1e-6);
    uint64_t sample = 1;
    s.eval(0, x, v, true);
    peaks(), keep(0);
    double lossWas = s.lossPower, driveWas = s.drivePower;
    while (t < o.duration * (1 - 1e-12)) {
        if (out.steps + out.rejected >= o.maxSteps) return true;   // (complete stays false)
        if (o.progress && (out.steps + out.rejected) % 512 == 0 && !o.progress(t / o.duration)) return true;
        const double next = std::min(double(sample) * o.sample, o.duration);
        double step = std::min(h, most);
        bool lands = t + step >= next - 1e-3 * step;
        if (lands) step = next - t;
        while (corner < corners.size() && corners[corner] <= t * (1 + 1e-12)) ++corner;
        const bool turns = corner < corners.size() && t + step > corners[corner] && !(lands && corners[corner] >= next);
        if (turns) lands = false, step = corners[corner] - t;
        // (s holds f, K, C at t, x, v)  W = M - gh C - (gh)^2 K
        const double gh = g * step;
        for (size_t i = 0; i < n * n; ++i) lu.A[i] = -gh * s.C[i] - gh * gh * s.K[i];
        for (size_t i = 0; i < n; ++i) lu.A[i * n + i] += m.axes[i].inertia;
        for (size_t i = 0; i < n; ++i)
            if (s.told[i] >= 0) {   // (its row says how it goes)
                std::fill_n(lu.A.begin() + long(i * n), n, 0.0);
                lu.A[i * n + i] = 1;
            }
        bool ok = lu.factor();
        double e = 0;
        if (ok) {
            f0 = s.f;
            // sign: 1 in the first stage, -1 in the second. A told axis goes straight to where it is told, in both.
            auto stage = [&](std::vector<double>& Fx, std::vector<double>& kv, std::vector<double>& kx, double sign) {
                for (size_t i = 0; i < n; ++i)
                    if (s.told[i] >= 0) {
                        kv[i] = sign * (s.toldV(i, t + step) - v[i]) / step;
                        Fx[i] = sign * (s.toldX(i, t + step) - x[i]) / step - gh * kv[i];
                    } else {
                        kv[i] += sign * gh * s.dt[i];
                    }
                for (size_t i = 0; i < n; ++i)
                    if (s.told[i] < 0)
                        for (size_t j = 0; j < n; ++j) kv[i] += gh * s.K[i * n + j] * Fx[j];
                lu.solve(kv);
                for (size_t i = 0; i < n; ++i) kx[i] = Fx[i] + gh * kv[i];
            };
            k1v = f0, x2 = v;
            stage(x2, k1v, k1x, 1);
            for (size_t i = 0; i < n; ++i) x2[i] = x[i] + step * k1x[i], v2[i] = v[i] + step * k1v[i];
            s.eval(t + step, x2, v2, false);   // (K and C stay as they were)
            for (size_t i = 0; i < n; ++i) k2v[i] = s.f[i] - 2 * m.axes[i].inertia * k1v[i], x2[i] = v2[i] - 2 * k1x[i];
            stage(x2, k2v, k2x, -1);
            for (size_t i = 0; i < n; ++i) {
                const MechAxis& a = m.axes[i];
                x2[i] = x[i] + step * (1.5 * k1x[i] + 0.5 * k2x[i]);
                v2[i] = v[i] + step * (1.5 * k1v[i] + 0.5 * k2v[i]);
                // against the first-order step inside it; small amounts: a hundredth of a micrometre, of a millirad
                const double floorX = a.slides ? 1e-8 : 1e-6, floorV = a.slides ? 1e-4 : 1e-2;
                e = std::max(e, std::fabs(step / 2 * (k1x[i] + k2x[i])) / (floorX + o.tolerance * std::min(a.slides ? 0.1 : 1.0, std::max(std::fabs(x[i]), std::fabs(x2[i])))));
                e = std::max(e, std::fabs(step / 2 * (k1v[i] + k2v[i])) / (floorV + o.tolerance * std::max(std::fabs(v[i]), std::fabs(v2[i]))) * (tight[i] ? 1 : 0.1));
            }
            // and the forces that error makes in what is stiff: a micrometre is nothing to a wheel's place, but much to
            // the force on its teeth
            for (size_t i = 0; i < n; ++i) {
                double wrong = 0;
                for (size_t j = 0; j < n; ++j)
                    if (const double k = s.K[i * n + j]; k != 0) wrong += k * step / 2 * (k1x[j] + k2x[j]);
                const double scale = std::max({s.size[i], 0.02 * largest[i], m.axes[i].inertia});
                e = std::max(e, std::fabs(wrong) / (50 * o.tolerance * scale));
            }
            ok = std::isfinite(e);
        }
        if ((!ok || e > 1) && step > least) {
            ++out.rejected;
            h = std::max(least, step * (ok ? std::clamp(0.9 / std::sqrt(e), 0.1, 0.8) : 0.1));
            s.eval(t, x, v, true);
            continue;
        }
        if (!ok) return fail(err, "the simulation ran away: look for a stiffness or a mass that is far off");
        t = lands ? next : turns ? corners[corner] : t + step;
        for (size_t i = 0; i < n; ++i)
            if (s.told[i] >= 0) out.driveWork += m.axes[i].inertia / 2 * (v2[i] * v2[i] - v[i] * v[i]);
        x.swap(x2), v.swap(v2);
        ++out.steps;
        s.eval(t, x, v, true);
        for (size_t i = 0; i < n; ++i) largest[i] = std::max(largest[i], s.size[i]);
        peaks();
        out.frictionLoss += (lossWas + s.lossPower) / 2 * step;
        out.driveWork += (driveWas + s.drivePower) / 2 * step;
        lossWas = s.lossPower, driveWas = s.drivePower;
        if (lands) keep(t), ++sample;
        const double grow = std::clamp(0.9 / std::sqrt(std::max(e, 1e-8)), 0.2, 4.0);
        h = lands || turns ? std::max(h, step * grow) : step * grow;   // (a step cut short to land says little)
        if ((lands || turns) && e > 0.5) h = step * grow;
    }
    out.complete = true;
    return true;
}

// ---- gears -----------------------------------------------------------------------------------------------------

bool gearMesh(const GearPairParams& p, int axisA, int axisB, MechMesh& out, GearPairInfo* info, std::string* err) {
    const bool rack = p.teethB == 0;
    if (!finite({p.module, p.pressureAngle, p.helixAngle, p.faceWidth, p.toothDepth, p.thinning, p.centreDistance, p.friction}) || p.module <= 0 || p.faceWidth <= 0 || p.friction < 0 ||
        p.toothDepth <= 0)
        return fail(err, "module and face width: more than 0");
    if (p.pressureAngle < 5 || p.pressureAngle > 40 || std::fabs(p.helixAngle) > 60) return fail(err, "pressure angle: 5 .. 40 degrees; helix: up to 60");
    if (p.teethA < 4 || p.teethB < 0 || (!rack && p.teethB < 4) || p.teethA > 100000 || p.teethB > 100000) return fail(err, "at least 4 teeth");
    if (p.internal && p.teethB <= p.teethA) return fail(err, "a ring gear needs more teeth than what turns in it");
    if (!finite({p.materialA.youngs, p.materialB.youngs}) || p.materialA.youngs <= 0 || p.materialB.youngs <= 0) return fail(err, "Young's modulus: more than 0");
    const double al = rad(p.pressureAngle), m = p.module, rA = m * p.teethA / 2, rB = m * p.teethB / 2;
    const double bA = rA * std::cos(al), bB = rB * std::cos(al), add = m * p.toothDepth;
    GearPairInfo I;
    I.baseA = bA, I.baseB = rack ? 0 : bB;
    const double sum = p.internal ? rB - rA : rA + rB, bases = p.internal ? bB - bA : bA + bB;
    double aw = al, play = std::max(0.0, p.thinning) * std::cos(al);
    double centre = 0;
    if (!rack) {
        I.centreDistance = sum;
        centre = p.centreDistance > 0 ? p.centreDistance : sum;
        if (centre < bases || std::fabs(centre - sum) > 3 * m) return fail(err, "they are not at a distance where these teeth mesh");
        aw = std::acos(std::min(1.0, bases / centre));
        play += (p.internal ? -1 : 1) * 2 * bases * (involute(aw) - involute(al));
    } else if (p.centreDistance > 0) {   // (from the pinion's centre to the rack's pitch line)
        I.centreDistance = rA;
        play += 2 * (p.centreDistance - rA) * std::sin(al);
    }
    I.backlash = std::fabs(play) < 1e-12 ? 0 : play;
    I.workingAngle = aw * 180 / kPi;
    const double tipA = std::sqrt(std::max(0.0, (rA + add) * (rA + add) - bA * bA));
    double path;
    if (rack) path = tipA - rA * std::sin(al) + add / std::sin(al);
    else if (p.internal) path = tipA - std::sqrt(std::max(0.0, (rB - add) * (rB - add) - bB * bB)) + centre * std::sin(aw);
    else path = tipA + std::sqrt(std::max(0.0, (rB + add) * (rB + add) - bB * bB)) - centre * std::sin(aw);
    const double across = path / (kPi * m * std::cos(al));
    const double overlap = p.faceWidth * std::tan(rad(std::fabs(p.helixAngle))) / (kPi * m);
    I.contactRatio = across + overlap;
    // ISO 6336-1: a pair of steel teeth 14 N/(mm um) of face; the mean of those in mesh 0.75 eps + 0.25 of that
    const double Est = 206e9, E = 2 * p.materialA.youngs * p.materialB.youngs / (p.materialA.youngs + p.materialB.youngs);
    I.stiffness = 14e9 * E / Est * p.faceWidth * (0.75 * std::max(1.0, across) + 0.25) * std::cos(rad(p.helixAngle));
    // Tooth friction loses mu pi (1/zA +- 1/zB) (1 - e + e1^2 + e2^2) of the power; taken with an even share each side
    const double inv = rack ? 1.0 / p.teethA : p.internal ? 1.0 / p.teethA - 1.0 / p.teethB : 1.0 / p.teethA + 1.0 / p.teethB;
    const double half = across / 2, lossFactor = kPi * inv * std::max(0.25, 1 - across + 2 * half * half) / std::cos(rad(p.helixAngle));
    I.efficiency = 1 - p.friction * lossFactor;
    if (info) *info = I;
    if (across < 1) return fail(err, "contact ratio under 1: the teeth let go of each other");
    if (I.backlash < 0) return fail(err, "too close: the teeth jam");

    out = MechMesh{};
    out.a = axisA, out.b = axisB;
    out.normalA = bA;
    out.normalB = rack ? std::cos(al) : p.internal ? -bB : bB;
    // (the mean sliding, along the pitch line: half the loss on each)
    out.slideA = lossFactor / 2 * out.normalA, out.slideB = -lossFactor / 2 * out.normalB;
    out.stiffness = I.stiffness;
    out.friction = p.friction;
    out.backlash = I.backlash;
    out.contactRatio = overlap > 0.5 ? 0 : across;   // (slanted teeth take over gradually)
    out.teethPerUnit = p.teethA / (2 * kPi);
    return true;
}

namespace {
// A thread's flank: turning by u at radius r and advancing by w. `flank`: the pressure angle square to the thread.
bool threadMesh(double lead, double r, double flank, double mu, double k, double backlash, double perTurn, double perB, MechMesh& out, bool* locks, std::string* err) {
    if (!finite({lead, r, flank, mu, k, backlash, perB}) || lead == 0 || r <= 0 || mu < 0 || k <= 0 || backlash < 0 || flank < 0 || flank > 45)
        return fail(err, "lead, radius and stiffness: more than 0; flank angle 0 .. 45 degrees");
    const double g = std::atan2(std::fabs(lead), 2 * kPi * r), hand = lead > 0 ? 1 : -1, c = std::cos(rad(flank));
    out = MechMesh{};
    // the flank's normal is tilted by the pressure angle: only c of the normal force is in this plane, so friction,
    // which is mu of the whole, is 1 / c larger against it
    out.normalA = perTurn * hand * r * std::sin(g), out.normalB = -perB * std::cos(g);
    out.slideA = perTurn * r * std::cos(g), out.slideB = perB * hand * std::sin(g);
    out.friction = mu / c;
    out.stiffness = k, out.backlash = backlash;
    if (locks) *locks = std::tan(g) < mu / c;
    return true;
}
} // namespace

bool wormMesh(const WormParams& p, int worm, int wheel, MechMesh& out, bool* selfLocking, std::string* err) {
    if (!(p.wheelRadius > 0)) return fail(err, "wheel radius: more than 0");
    if (!threadMesh(p.lead, p.wormRadius, p.pressureAngle, p.friction, p.stiffness, p.backlash, 1, p.wheelRadius, out, selfLocking, err)) return false;
    out.a = worm, out.b = wheel;
    return true;
}

bool screwMesh(double lead, double pitchRadius, double flankAngle, double friction, double stiffness, double backlash, int screw, int nut, MechMesh& out, bool* selfLocking, std::string* err) {
    if (!threadMesh(lead, pitchRadius, flankAngle, friction, stiffness, backlash, 1, 1, out, selfLocking, err)) return false;
    out.a = screw, out.b = nut;
    return true;
}

GearStress gearStress(const GearPairParams& p, double normalForce) {
    GearStress s;
    const double al = rad(p.pressureAngle), Ft = std::fabs(normalForce) * std::cos(al), b = p.faceWidth;
    if (p.module <= 0 || b <= 0 || p.teethA < 4) return s;
    auto lewis = [](int z) { return kPi * (z > 0 ? 0.154 - 0.912 / z : 0.154); };   // (20 degree full depth; 0: a rack)
    const double Y = std::min(lewis(p.teethA), p.teethB > 0 && !p.internal ? lewis(p.teethB) : lewis(0));
    s.bending = Ft / (b * p.module * std::max(0.05, Y));
    const double nuA = p.materialA.poisson, nuB = p.materialB.poisson;
    const double ZE = std::sqrt(1 / (kPi * ((1 - nuA * nuA) / p.materialA.youngs + (1 - nuB * nuB) / p.materialB.youngs)));
    const double ZH = std::sqrt(2 / (std::cos(al) * std::cos(al) * std::tan(al)));
    const double u = p.teethB > 0 ? double(p.teethB) / p.teethA : 0, ratio = p.teethB == 0 ? 1 : p.internal ? (u - 1) / u : (u + 1) / u;
    s.contact = ZE * ZH * std::sqrt(Ft / (p.module * p.teethA * b) * ratio);
    return s;
}

// ---- springs and screws ----------------------------------------------------------------------------------------

bool coilSpring(const CoilSpring& s, CoilSpringInfo& out, std::string* err) {
    out = CoilSpringInfo();
    if (!finite({s.wire, s.diameter, s.coils, s.free, s.density, s.material.youngs}) || s.wire <= 0 || s.coils <= 0 || s.density <= 0 || s.material.youngs <= 0)
        return fail(err, "wire, coils, density: more than 0");
    if (s.diameter < 2 * s.wire) return fail(err, "the coil must be at least twice the wire across");
    out.rate = s.material.shear() * std::pow(s.wire, 4) / (8 * std::pow(s.diameter, 3) * s.coils);
    out.solid = (s.coils + 2) * s.wire;
    if (s.free <= out.solid) return fail(err, "it is longer closed than free");
    const double wireArea = kPi / 4 * s.wire * s.wire, active = kPi * s.diameter * s.coils * wireArea * s.density;
    out.mass = kPi * s.diameter * (s.coils + 2) * wireArea * s.density;
    out.surge = 0.5 * std::sqrt(out.rate / active);   // both ends held
    out.buckles = s.free > 4 * s.diameter;
    return true;
}

double coilSpringStress(const CoilSpring& s, double force) {
    const double C = s.diameter / s.wire, wahl = (4 * C - 1) / (4 * C - 4) + 0.615 / C;
    return wahl * 8 * std::fabs(force) * s.diameter / (kPi * std::pow(s.wire, 3));
}

bool boltedJoint(const BoltedJointParams& p, BoltedJoint& out, std::string* err) {
    out = BoltedJoint();
    if (!finite({p.diameter, p.pitch, p.grip, p.torque, p.frictionThread, p.frictionHead, p.strength}) || p.diameter <= 0 || p.pitch <= 0 || p.pitch >= p.diameter / 2 || p.grip <= 0 ||
        p.torque < 0 || p.frictionThread < 0 || p.frictionHead < 0 || p.strength <= 0)
        return fail(err, "diameter, pitch and grip: more than 0; torque and friction: 0 or more");
    const double d = p.diameter, d2 = d - 0.6495 * p.pitch, d3 = d - 1.2269 * p.pitch, As = kPi / 4 * std::pow((d2 + d3) / 2, 2);
    const double head = 1.3 * d;   // mean diameter the head rubs on
    out.preload = p.torque / (0.159 * p.pitch + 0.577 * d2 * p.frictionThread + head / 2 * p.frictionHead);
    out.boltStiffness = p.bolt.youngs * As / (p.grip + 0.8 * d);   // (and what stretches in the head and the nut)
    const double q = 0.5774;
    out.clampStiffness = q * kPi * p.clamped.youngs * d / (2 * std::log(5 * (q * p.grip + 0.5 * d) / (q * p.grip + 2.5 * d)));
    out.loadShare = out.boltStiffness / (out.boltStiffness + out.clampStiffness);
    out.separation = out.preload / (1 - out.loadShare);
    // class 8.8: 800 MPa tensile, 0.8 of it yield
    const double tensile = std::floor(p.strength + 1e-9) * 100e6, yield = tensile * (p.strength - std::floor(p.strength + 1e-9));
    if (yield < 0.3 * tensile) return fail(err, "strength: a property class such as 8.8, 10.9 or 12.9");
    out.yieldLoad = yield * As;
    out.utilisation = out.preload / out.yieldLoad;
    return true;
}

} // namespace animus
