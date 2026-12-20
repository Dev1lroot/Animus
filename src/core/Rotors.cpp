// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Rotors.h"

#include "Solids.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace animus {

const char* rotorKindName(RotorKind k) {
    switch (k) {
    case RotorKind::MarinePropeller: return "Marine Propeller";
    case RotorKind::AircraftPropeller: return "Aircraft Propeller";
    case RotorKind::AxialFan: return "Axial Fan";
    case RotorKind::PitchedBladeTurbine: return "Pitched Blade Turbine";
    case RotorKind::RushtonTurbine: return "Rushton Turbine";
    case RotorKind::CentrifugalImpeller: return "Centrifugal Impeller";
    }
    return "Rotor";
}

bool rotorIsAxial(RotorKind k) { return k <= RotorKind::PitchedBladeTurbine; }

RotorParams rotorDefaults(RotorKind kind, double D) {
    RotorParams p;
    p.kind = kind;
    p.diameter = D;
    switch (kind) {
    case RotorKind::MarinePropeller:
        p.blades = 3;
        p.hubDiameter = 0.2 * D;
        p.hubLength = 0.3 * D;
        p.bore = 0.06 * D;
        p.nose = HubNose::BossCap;
        p.pitch = 0.9 * D;
        p.bladeWidth = 0.42 * D;
        p.skew = 20;
        p.rake = 5;
        p.rootThickness = 0.04 * D;
        p.tipThickness = 0.008 * D;
        p.section = BladeSection::Ogival;
        p.camber = 0;
        break;
    case RotorKind::AircraftPropeller:
        p.blades = 2;
        p.hubDiameter = 0.12 * D;
        p.hubLength = 0.1 * D;
        p.bore = 0.04 * D;
        p.nose = HubNose::Spinner;
        p.pitch = 0.65 * D;
        p.bladeWidth = 0.09 * D;
        p.skew = 0;
        p.rake = 0;
        p.rootThickness = 0.02 * D;
        p.tipThickness = 0.006 * D;
        p.section = BladeSection::Airfoil;
        p.camber = 0.04;
        break;
    case RotorKind::AxialFan:
        p.blades = 7;
        p.hubDiameter = 0.45 * D;
        p.hubLength = 0.22 * D;
        p.bore = 0.03 * D;
        p.nose = HubNose::None;
        p.pitch = 1.2 * D;
        p.bladeWidth = 0.3 * D;
        p.skew = 25;
        p.rake = 0;
        p.rootThickness = p.tipThickness = 0.01 * D;
        p.section = BladeSection::Flat;
        p.camber = 0.06;
        break;
    case RotorKind::PitchedBladeTurbine:
        p.blades = 4;
        p.hubDiameter = 0.2 * D;
        p.hubLength = 0.18 * D;
        p.bore = 0.06 * D;
        p.nose = HubNose::None;
        p.bladeAngle = 45;
        p.bladeWidth = 0.2 * D;
        p.skew = 0;
        p.rake = 0;
        p.rootThickness = p.tipThickness = 0.015 * D;
        p.section = BladeSection::Flat;
        p.camber = 0;
        break;
    case RotorKind::RushtonTurbine:
        p.blades = 6;
        p.hubDiameter = 0.15 * D;
        p.hubLength = 0.2 * D;
        p.bore = 0.05 * D;
        p.nose = HubNose::None;
        p.outletWidth = 0.2 * D;
        p.bladeThickness = 0.015 * D;
        p.discThickness = 0.02 * D;
        break;
    case RotorKind::CentrifugalImpeller:
        p.blades = 6;
        p.hubDiameter = 0.18 * D;
        p.hubLength = 0.12 * D;
        p.bore = 0.06 * D;
        p.nose = HubNose::None;
        p.shroud = ImpellerShroud::Closed;
        p.inletDiameter = 0.45 * D;
        p.inletWidth = 0.12 * D;
        p.outletWidth = 0.06 * D;
        p.inletAngle = 30;
        p.outletAngle = 25;
        p.bladeThickness = 0.015 * D;
        p.discThickness = 0.02 * D;
        break;
    }
    return p;
}

namespace {

constexpr double kDeg = kPi / 180;

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

std::string fmtNum(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", std::round(v * 100) / 100);
    return buf;
}

std::string fmtMM(double meters) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", std::round(meters * 1000 * 100) / 100);
    return buf;
}

// Soft (smooth, undrawn) edges between vertex pairs, once the faces are in.
void soften(Mesh& m, const std::vector<std::pair<Id, Id>>& pairs) {
    for (const auto& [a, b] : pairs) {
        if (a == b) continue;
        const Id e = m.findEdge(a, b);
        if (e != kNone) m.edges[e].soft = m.edges[e].smooth = true;
    }
}

// ---- a closed shell of triangles ------------------------------------------------

// Points and triangles of one closed shell. Triangles are wound one way; the
// shell turns them all if they enclose a negative volume, so they face out.
struct TriShell {
    std::vector<Vec3> pts;
    std::vector<std::array<int, 3>> tris;
    std::vector<std::pair<int, int>> soft;

    int add(const Vec3& p) {
        pts.push_back(p);
        return (int)pts.size() - 1;
    }
    void tri(int a, int b, int c) { tris.push_back({a, b, c}); }
    // A quad a-b-c-d as two triangles, its diagonal soft.
    void quad(int a, int b, int c, int d) {
        tri(a, b, c);
        tri(a, c, d);
        soft.push_back({a, c});
    }
    void emit(Mesh& m, bool mirrorY) const {
        std::vector<Vec3> P = pts;
        if (mirrorY)
            for (Vec3& q : P) q.y = -q.y;
        double vol = 0;
        for (const auto& t : tris) vol += P[t[0]].dot(P[t[1]].cross(P[t[2]]));
        const bool flip = vol < 0;
        std::vector<Id> ids(P.size());
        for (size_t i = 0; i < P.size(); ++i) ids[i] = m.addVertex(P[i]);
        for (const auto& t : tris) {
            const int a = t[0], b = flip ? t[2] : t[1], c = flip ? t[1] : t[2];
            const Vec3 n = (P[b] - P[a]).cross(P[c] - P[a]);
            if (n.length() < 1e-18) continue;
            m.addFaceRaw({ids[a], ids[b], ids[c]}, {}, n);
        }
        std::vector<std::pair<Id, Id>> s;
        for (const auto& [a, b] : soft) s.push_back({ids[a], ids[b]});
        soften(m, s);
    }
};

// ---- surfaces of revolution ----------------------------------------------------

struct ProfilePt {
    double r, z;
    bool smooth = false; // the profile turns smoothly here (a soft ring)
};

// Revolves a closed profile (r, z), counter-clockwise with r to the right and z
// up, about the Z axis into a closed solid. Points on the axis (r = 0) make
// cone tips; level stretches make flat rings (one face, with a hole).
void revolve(Mesh& m, const std::vector<ProfilePt>& prof, int N, double phase = 0) {
    const int n = (int)prof.size();
    std::vector<std::vector<Id>> rings(n);
    for (int i = 0; i < n; ++i) {
        if (prof[i].r < 1e-12) {
            rings[i] = std::vector<Id>(N, m.addVertex(Vec3(0, 0, prof[i].z)));
            continue;
        }
        for (int k = 0; k < N; ++k) {
            const double a = phase + 2 * kPi * k / N;
            rings[i].push_back(m.addVertex(Vec3(prof[i].r * std::cos(a), prof[i].r * std::sin(a), prof[i].z)));
        }
    }
    std::vector<std::pair<Id, Id>> soft;
    std::vector<char> curved(n, 0); // a ring that bounds a revolved (not flat) face
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        const ProfilePt &A = prof[i], &B = prof[j];
        if (A.r < 1e-12 && B.r < 1e-12) continue;
        const double dr = B.r - A.r, dz = B.z - A.z;
        if (std::fabs(dz) < 1e-12) {
            // Flat ring: normal (0, -dr) in the profile plane.
            const int outer = A.r > B.r ? i : j, inner = outer == i ? j : i;
            std::vector<std::vector<Id>> holes;
            if (prof[inner].r > 1e-12) holes.push_back(rings[inner]);
            m.addFaceRaw(rings[outer], holes, Vec3(0, 0, dr > 0 ? -1 : 1));
            continue;
        }
        curved[i] = curved[j] = 1;
        for (int k = 0; k < N; ++k) {
            const int k1 = (k + 1) % N;
            const double a = phase + 2 * kPi * (k + 0.5) / N;
            const Vec3 hint(dz * std::cos(a), dz * std::sin(a), -dr);
            std::vector<Id> loop = {rings[i][k], rings[i][k1], rings[j][k1], rings[j][k]};
            loop.erase(std::unique(loop.begin(), loop.end()), loop.end());
            if (loop.front() == loop.back()) loop.pop_back();
            m.addFaceRaw(loop, {}, hint);
            soft.push_back({rings[i][k], rings[j][k]});
        }
    }
    for (int i = 0; i < n; ++i)
        if (prof[i].smooth && prof[i].r > 1e-12)
            for (int k = 0; k < N; ++k) soft.push_back({rings[i][k], rings[i][(k + 1) % N]});
    soften(m, soft);
    // Circles where the profile turns sharply: one curve each.
    for (int i = 0; i < n; ++i) {
        if (prof[i].smooth || prof[i].r < 1e-12 || !curved[i]) continue;
        const Id c = m.newCurveId();
        for (int k = 0; k < N; ++k) {
            const Id e = m.findEdge(rings[i][k], rings[i][(k + 1) % N]);
            if (e != kNone) m.edges[e].curve = c;
        }
    }
    m.touch();
}

// ---- flat-bottomed blades (impellers, Rushton) -----------------------------------

// A blade standing on the plane z = z0, its outline sides A and B (A0..An and
// B0..Bn, the two faces of the blade from end to end), its top at heights
// topA/topB: vertical walls, a flat bottom and a (possibly sloping) top.
void prismBlade(Mesh& m, const std::vector<Vec2>& A, const std::vector<Vec2>& B, const std::vector<double>& topA,
                const std::vector<double>& topB, double z0, bool mirrorY) {
    TriShell s;
    const int n = (int)A.size();
    std::vector<int> a0(n), b0(n), a1(n), b1(n);
    for (int i = 0; i < n; ++i) {
        a0[i] = s.add(Vec3(A[i].x, A[i].y, z0));
        b0[i] = s.add(Vec3(B[i].x, B[i].y, z0));
        a1[i] = s.add(Vec3(A[i].x, A[i].y, topA[i]));
        b1[i] = s.add(Vec3(B[i].x, B[i].y, topB[i]));
    }
    // Walls: side A, the outer end, side B, the inner end. Bottom and top as
    // strips across the blade (A_i, A_i+1, B_i+1, B_i).
    for (int i = 0; i + 1 < n; ++i) {
        s.quad(a0[i], a0[i + 1], a1[i + 1], a1[i]);
        s.quad(b0[i + 1], b0[i], b1[i], b1[i + 1]);
        s.quad(a0[i + 1], a0[i], b0[i], b0[i + 1]);
        s.quad(a1[i], a1[i + 1], b1[i + 1], b1[i]);
    }
    for (int i = 1; i + 1 < n; ++i) { // the blade's faces are smooth along it
        s.soft.push_back({a0[i], b0[i]});
        s.soft.push_back({a1[i], b1[i]});
        s.soft.push_back({a0[i], a1[i]});
        s.soft.push_back({b0[i], b1[i]});
    }
    s.quad(a0[n - 1], b0[n - 1], b1[n - 1], a1[n - 1]);
    s.quad(b0[0], a0[0], a1[0], b1[0]);
    s.emit(m, mirrorY);
    m.touch();
}

// ---- axial blades ------------------------------------------------------------------

// Chord along the span (x: 0 at the hub, 1 at the tip), the widest 1.
double chordShape(RotorKind k, double x) {
    switch (k) {
    case RotorKind::MarinePropeller: {
        auto g = [](double t) { return (0.62 + 0.55 * t - 0.17 * t * t) * std::sqrt(std::max(0.0, 1 - t * t * t * t)); };
        return std::max(0.12, g(x) / 0.8295);
    }
    case RotorKind::AircraftPropeller: {
        double c = x < 0.15 ? 0.6 + 0.4 * x / 0.15 : 1 - 0.5 * (x - 0.15) / 0.85;
        if (x > 0.85) c *= std::sqrt(std::max(0.0, 1 - std::pow((x - 0.85) / 0.15, 2)));
        return std::max(0.18, c);
    }
    case RotorKind::AxialFan: return 0.75 + 0.25 * x;
    default: return 1;
    }
}

struct AxialBlade {
    std::vector<std::vector<Vec3>> loops; // per station, the section: upper LE→TE, then lower TE→LE
    std::vector<char> corner;             // per section point: a sharp corner
    double area = 0, rootAngle = 0, tipAngle = 0, tipZmin = 0, tipZmax = 0;
};

bool axialBlade(const RotorParams& p, double rRoot, double rTip, double zMid, AxialBlade& B, std::string* err) {
    const double rh = p.hubDiameter / 2;
    // Spanwise pieces: the last, at the tip, not too short either.
    int S = p.spanSteps;
    while (S > 2 && (rTip - rh) * (1 - std::cos(0.5 * kPi / S)) < 10 * kTol) --S;
    int K = p.chordSteps;
    const bool constAngle = p.kind == RotorKind::PitchedBladeTurbine;
    const double twoPiOverZ = 2 * kPi / p.blades;
    auto angleAt = [&](double r) { return constAngle ? p.bladeAngle * kDeg : std::atan2(p.pitch, 2 * kPi * r); };
    // The stations: radius, angle, thickness and chord.
    struct Station { double x, r, phi, t, c; };
    std::vector<Station> st;
    double cMin = 1e30;
    for (int i = 0; i <= S; ++i) {
        // Station 0 is inside the hub; the rest from the hub out, closer at the tip.
        const double x = i == 0 ? 0 : std::sin(0.5 * kPi * i / S);
        const double r = i == 0 ? rRoot : rh + (rTip - rh) * x;
        const double phi = angleAt(r);
        const double t = p.rootThickness + (p.tipThickness - p.rootThickness) * x;
        double c = p.bladeWidth * chordShape(p.kind, x);
        if (p.ducted) c = std::max(c, 0.8 * p.bladeWidth);
        // It must fit the hub along the axis and not run into the next blade.
        const double cs = std::sin(phi), cc = std::cos(phi);
        if (cs > 1e-6) c = std::min(c, (0.85 * p.hubLength - t * cc) / cs);
        if (cc > 1e-6) c = std::min(c, (0.92 * twoPiOverZ * r - t * cs) / cc);
        if (c < 1.5 * t || c <= 0) {
            if (r <= rh * 1.5)
                return fail(err, "The blades do not fit on the hub: make it longer or wider, or use fewer or narrower blades.");
            return fail(err, "The blades are too close together: use fewer, narrower or thinner blades.");
        }
        st.push_back({x, r, phi, t, c});
        cMin = std::min(cMin, c);
    }
    // Chordwise points, closer together at the edges, but not so close that
    // the joining would weld them (small blades: evener, then fewer).
    const double gap = 10 * kTol / cMin;
    K = std::min(K, (int)std::floor(1 / gap));
    if (K < 2) return fail(err, "The blades are too small to model: make them wider.");
    const double a = 0.5 * (1 - std::cos(kPi / K));
    const double w = a >= gap ? 0 : std::clamp((gap - a) / (1.0 / K - a), 0.0, 1.0);
    std::vector<double> xs(K + 1);
    for (int k = 0; k <= K; ++k) xs[k] = (1 - w) * 0.5 * (1 - std::cos(kPi * k / K)) + w * double(k) / K;
    const int M = 2 * (K + 1);
    B.corner.assign(M, 0);
    if (p.section != BladeSection::Airfoil) B.corner[0] = B.corner[M - 1] = 1;
    B.corner[K] = B.corner[K + 1] = 1;
    double prevR = rRoot, prevC = 0;
    for (int i = 0; i <= S; ++i) {
        const double x = st[i].x, r = st[i].r, phi = st[i].phi, t = st[i].t, c = st[i].c;
        const double cs = std::sin(phi), cc = std::cos(phi);
        if (i == 1) B.rootAngle = phi / kDeg;
        if (i == S) B.tipAngle = phi / kDeg;
        if (i > 1) B.area += 0.5 * (c + prevC) * (r - prevR);
        prevR = r;
        prevC = c;
        const double skewA = -p.skew * kDeg * x * x;
        const double z0 = zMid - std::max(0.0, r - rh) * std::tan(p.rake * kDeg);
        const double hmin = std::max(0.03 * t, 4 * kTol);
        std::vector<Vec3> loop(M);
        auto place = [&](double xc, double n) {
            const double a = c * (0.5 - xc);
            const double u = r * skewA + a * cc - n * cs;
            const double z = z0 + a * cs + n * cc;
            const double th = u / r;
            return Vec3(r * std::cos(th), r * std::sin(th), z);
        };
        for (int k = 0; k <= K; ++k) {
            const double xc = xs[k];
            double up = 0, lo = 0;
            double camber = 0;
            if (p.section != BladeSection::Ogival && p.camber != 0) {
                const double mc = p.camber, pp = 0.4;
                camber = c * (xc < pp ? mc / (pp * pp) * (2 * pp * xc - xc * xc)
                                      : mc / ((1 - pp) * (1 - pp)) * ((1 - 2 * pp) + 2 * pp * xc - xc * xc));
            }
            switch (p.section) {
            case BladeSection::Flat: up = t / 2, lo = -t / 2; break;
            case BladeSection::Ogival: {
                const double s = 2 * xc - 1;
                up = std::max(hmin, t * (1 - s * s));
                lo = -hmin;
                break;
            }
            case BladeSection::Airfoil: {
                const double yt = 5 * t *
                                  (0.2969 * std::sqrt(xc) - 0.1260 * xc - 0.3516 * xc * xc + 0.2843 * xc * xc * xc -
                                   0.1036 * xc * xc * xc * xc);
                up = std::max(hmin, yt);
                lo = -up;
                break;
            }
            }
            loop[k] = place(xc, camber + up);
            loop[M - 1 - k] = place(xc, camber + lo);
        }
        if (i == S) {
            B.tipZmin = 1e30, B.tipZmax = -1e30;
            for (const Vec3& q : loop) B.tipZmin = std::min(B.tipZmin, q.z), B.tipZmax = std::max(B.tipZmax, q.z);
        }
        B.loops.push_back(std::move(loop));
    }
    return true;
}

void emitAxialBlade(Mesh& m, const AxialBlade& B, double turn, bool mirrorY) {
    TriShell s;
    const int S = (int)B.loops.size() - 1, M = (int)B.loops[0].size(), K = M / 2 - 1;
    const double ca = std::cos(turn), sa = std::sin(turn);
    std::vector<std::vector<int>> id(S + 1, std::vector<int>(M));
    for (int i = 0; i <= S; ++i)
        for (int j = 0; j < M; ++j) {
            const Vec3& q = B.loops[i][j];
            id[i][j] = s.add(Vec3(q.x * ca - q.y * sa, q.x * sa + q.y * ca, q.z));
        }
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < M; ++j) {
            const int j1 = (j + 1) % M;
            s.quad(id[i][j], id[i][j1], id[i + 1][j1], id[i + 1][j]);
            if (!B.corner[j]) s.soft.push_back({id[i][j], id[i + 1][j]});
            if (i > 0) s.soft.push_back({id[i][j], id[i][j1]});
        }
    // Root and tip: strips from the upper side to the lower.
    for (int i : {0, S})
        for (int k = 0; k < K; ++k) {
            s.quad(id[i][k], id[i][k + 1], id[i][M - 2 - k], id[i][M - 1 - k]);
            if (k > 0) s.soft.push_back({id[i][k], id[i][M - 1 - k]});
        }
    s.emit(m, mirrorY);
}

// Unites `acc` (the blades) with a body of revolution (the hub, discs, a
// duct) made by `body` at a phase. Where an intersection lands on the body's facets just
// so, the union can come out unclosed: then the body is made again turned by a
// fraction of a facet (the same shape), and tried again.
template <class Body>
bool unite(Mesh& acc, int segments, Body body, std::string* err) {
    std::string e;
    for (int attempt = 0; attempt < 5; ++attempt) {
        Mesh b, out;
        body(b, attempt * 0.2371 * 2 * kPi / segments);
        if (!booleanMeshes(acc, b, BoolOp::Union, out, &e) || !isSolid(out)) continue;
        acc = std::move(out);
        return true;
    }
    return fail(err, "Could not join the blades to the hub" + (e.empty() ? std::string(": try other sizes or pieces.") : ": " + e));
}

// The hub: a cylinder with a bore, and a spinner in front or a boss cap behind
// (the bore then a blind hole from the other end).
std::vector<ProfilePt> hubProfile(const RotorParams& p, double z0, double len) {
    const double rh = p.hubDiameter / 2, rb = p.bore / 2;
    const double z1 = z0 + len, hd = 0.8 * len;
    const int arc = std::max(4, p.segments / 6);
    std::vector<ProfilePt> pr;
    switch (p.nose) {
    case HubNose::None:
        pr = {{rb, z0}, {rh, z0}, {rh, z1}, {rb, z1}};
        break;
    case HubNose::Spinner: {
        const double sl = 1.3 * rh;
        pr = {{rb, z0}, {rh, z0}, {rh, z1, true}};
        for (int k = 1; k < arc; ++k) {
            const double a = 0.5 * kPi * k / arc;
            pr.push_back({rh * std::cos(a), z1 + sl * std::sin(a), true});
        }
        pr.push_back({0, z1 + sl});
        if (rb > 0) pr.push_back({0, z0 + hd}), pr.push_back({rb, z0 + hd});
        break;
    }
    case HubNose::BossCap: {
        const double cl = 0.9 * rh;
        pr.push_back({0, z0 - cl});
        for (int k = 1; k < arc; ++k) {
            const double a = 0.5 * kPi * k / arc;
            pr.push_back({rh * std::sin(a), z0 - cl * std::cos(a), true});
        }
        pr.push_back({rh, z0, true});
        pr.push_back({rh, z1});
        pr.push_back({rb, z1});
        if (rb > 0) pr.push_back({rb, z1 - hd}), pr.push_back({0, z1 - hd});
        break;
    }
    }
    return pr;
}

bool checkCommon(const RotorParams& p, std::string* err) {
    if (!(p.diameter >= 0.002) || p.diameter > 100) return fail(err, "The diameter must be between 2 mm and 100 m.");
    if (p.segments < 8 || p.segments > 256) return fail(err, "Use 8 to 256 segments.");
    if (p.spanSteps < 2 || p.spanSteps > 64 || p.chordSteps < 2 || p.chordSteps > 64)
        return fail(err, "Use 2 to 64 pieces along and across the blades.");
    if (!(p.hubDiameter > 0)) return fail(err, "The hub needs a diameter.");
    if (p.bore < 0) return fail(err, "The bore cannot be negative.");
    if (p.bore > 0.75 * p.hubDiameter)
        return fail(err, "The bore is too large for the hub: at most " + fmtMM(0.75 * p.hubDiameter) + " mm.");
    if (p.bore > 0 && p.bore < 2.5e-5 * 2) return fail(err, "The bore is too small to model (0: none).");
    if (!(p.hubLength > 0)) return fail(err, "The hub needs a length.");
    return true;
}

bool buildAxial(const RotorParams& p, Mesh& out, RotorInfo& info, std::string* err) {
    const double R = p.diameter / 2, rh = p.hubDiameter / 2, rb = p.bore / 2;
    if (p.blades < 1 || p.blades > 24) return fail(err, "Use 1 to 24 blades.");
    if (rh > 0.8 * R) return fail(err, "The hub must be smaller than 80% of the diameter.");
    if (p.kind == RotorKind::PitchedBladeTurbine) {
        if (!(p.bladeAngle >= 5 && p.bladeAngle <= 90)) return fail(err, "The blade angle must be 5° to 90°.");
    } else if (!(p.pitch > 0)) return fail(err, "The pitch must be above zero.");
    if (!(p.bladeWidth > 0)) return fail(err, "The blades need a width.");
    if (!(p.rootThickness > 0) || !(p.tipThickness > 0)) return fail(err, "The blades need a thickness.");
    if (p.rootThickness > 0.5 * p.bladeWidth || p.tipThickness > 0.5 * p.bladeWidth)
        return fail(err, "The blades are thicker than half their width.");
    if (std::fabs(p.skew) > 75) return fail(err, "Keep the skew within ±75°.");
    if (std::fabs(p.rake) > 30) return fail(err, "Keep the rake within ±30°.");
    if (std::fabs(p.camber) > 0.12) return fail(err, "Keep the camber within ±12% of the chord.");

    const double ductT = p.ductThickness > 0 ? p.ductThickness : 0.03 * p.diameter;
    const double rTip = p.ducted ? R + 0.35 * ductT : R;
    const double rRoot = rb > 0 ? rh - 0.4 * (rh - rb) : 0.6 * rh;
    AxialBlade blade;
    if (!axialBlade(p, rRoot, rTip, p.hubLength / 2, blade, err)) return false;

    Mesh acc;
    for (int b = 0; b < p.blades; ++b) emitAxialBlade(acc, blade, 2 * kPi * b / p.blades, p.leftHand);
    acc.touch();
    const std::vector<ProfilePt> hub = hubProfile(p, 0, p.hubLength);
    if (!unite(acc, p.segments, [&](Mesh& m, double phase) { revolve(m, hub, p.segments, phase); }, err)) return false;
    if (p.ducted) {
        double zs0 = blade.tipZmin, zs1 = blade.tipZmax;
        const double m = 0.15 * (zs1 - zs0) + 0.2 * ductT;
        zs0 -= m, zs1 += m;
        if (p.ductLength > 0) {
            if (p.ductLength < zs1 - zs0)
                return fail(err, "The duct must be at least " + fmtMM(zs1 - zs0) + " mm long to hold the blade tips.");
            const double mid = (zs0 + zs1) / 2;
            zs0 = mid - p.ductLength / 2, zs1 = mid + p.ductLength / 2;
        }
        std::vector<ProfilePt> d;
        if (p.kind == RotorKind::MarinePropeller) {
            // A Kort nozzle: thin behind, a rounded mouth in front.
            const double flare = 0.4 * (zs1 - zs0);
            d = {{R, zs0}, {R + 0.45 * ductT, zs0}, {R + ductT, zs1, true}, {R + ductT, zs1 + flare},
                 {R + 0.7 * ductT, zs1 + flare}, {R, zs1}};
        } else {
            d = {{R, zs0}, {R + ductT, zs0}, {R + ductT, zs1}, {R, zs1}};
        }
        const int nd = std::max(p.segments, 64);
        if (!unite(acc, nd, [&](Mesh& m, double phase) { revolve(m, d, nd, phase); }, err)) return false;
    }
    info.rootAngle = blade.rootAngle;
    info.tipAngle = blade.tipAngle;
    info.areaRatio = p.blades * blade.area / (kPi * R * R);
    info.pitchRatio = p.kind == RotorKind::PitchedBladeTurbine && p.bladeAngle > 89.9 ? 0
                      : p.kind == RotorKind::PitchedBladeTurbine ? 2 * kPi * 0.7 * R * std::tan(p.bladeAngle * kDeg) / p.diameter
                                                               : p.pitch / p.diameter;
    out = std::move(acc);
    return true;
}

// Blades curved in the plane: dθ/dr = -1 / (r tan β), β from β1 to β2 (a
// backward-curved blade lags behind the turn going out).
struct PlaneBlade {
    std::vector<Vec2> A, B;
    std::vector<double> r; // radius of each station (of the middle line)
    double wrap = 0;
};

PlaneBlade curvedBlade(const RotorParams& p, double r0, double r1, double rEnd, double thetaOffset, int n) {
    PlaneBlade b;
    const double rIn = p.inletDiameter / 2;
    std::vector<Vec2> C;
    double th = 0;
    // Integrate from the inlet radius, so splitters follow the same curve.
    auto beta = [&](double r) {
        const double t = std::clamp((r - rIn) / (rEnd - rIn), 0.0, 1.0);
        return (p.inletAngle + (p.outletAngle - p.inletAngle) * t) * kDeg;
    };
    // (inside the inlet, on an open impeller's hub: straight out)
    auto dth = [&](double r) { return r < rIn ? 0.0 : -1 / (r * std::tan(beta(r))); };
    auto thetaAt = [&](double r) {
        // Simpson from rIn to r.
        if (r <= rIn) return 0.0;
        const int steps = 64;
        const double h = (r - rIn) / steps;
        double s = dth(rIn) + dth(r);
        for (int k = 1; k < steps; ++k) s += (k % 2 ? 4 : 2) * dth(rIn + k * h);
        return s * h / 3;
    };
    for (int i = 0; i <= n; ++i) {
        const double r = r0 + (r1 - r0) * i / n;
        th = thetaAt(r) + thetaOffset;
        C.push_back({r * std::cos(th), r * std::sin(th)});
        b.r.push_back(r);
    }
    b.wrap = std::fabs(thetaAt(r1) - thetaAt(r0));
    const double h = p.bladeThickness / 2;
    for (int i = 0; i <= n; ++i) {
        const Vec2 d = C[std::min(i + 1, n)] - C[std::max(i - 1, 0)];
        const double L = d.length();
        const Vec2 nrm(-d.y / L, d.x / L);
        Vec2 a = C[i] + nrm * h, c = C[i] - nrm * h;
        if (i == n) { // the outer ends on the rim circle
            a = a * (r1 / a.length());
            c = c * (r1 / c.length());
        }
        b.A.push_back(a);
        b.B.push_back(c);
    }
    return b;
}

bool buildCentrifugal(const RotorParams& p, Mesh& out, RotorInfo& info, std::string* err) {
    const double R = p.diameter / 2, rh = p.hubDiameter / 2;
    const int N = p.segments;
    if (p.blades < 2 || p.blades > 32) return fail(err, "Use 2 to 32 blades.");
    if (!(p.bladeThickness > 0)) return fail(err, "The blades need a thickness.");
    if (!(p.inletWidth > 0) || !(p.outletWidth > 0)) return fail(err, "The blades need a height at the inlet and the rim.");
    if (!(p.inletAngle >= 5 && p.inletAngle <= 175) || !(p.outletAngle >= 5 && p.outletAngle <= 175))
        return fail(err, "Blade angles must be 5° to 175° (90°: radial).");
    const bool open = p.shroud == ImpellerShroud::Open, closed = p.shroud == ImpellerShroud::Closed;
    const double r1 = p.inletDiameter / 2;
    if (!open && !(r1 > rh * 1.05)) return fail(err, "The inlet must be wider than the hub.");
    if (!(r1 < 0.85 * R)) return fail(err, "The inlet must be under 85% of the diameter.");
    if (rh > 0.6 * R) return fail(err, "The hub must be under 60% of the diameter.");
    const double td = p.discThickness;
    if (!open && !(td > 0)) return fail(err, "The disc needs a thickness.");
    const double rEnd = R * std::cos(kPi / N) * 0.999; // inside the rim's facets
    const double rStart = open ? rh - 0.3 * (rh - p.bore / 2) : r1;
    // The blades must not overlap at the inlet.
    if (p.bladeThickness * p.blades > 0.8 * 2 * kPi * std::max(rStart, rh))
        return fail(err, "The blades are too thick for the inlet: use fewer or thinner blades.");
    const int n = std::max(4, 2 * p.chordSteps);
    // Heights: open impellers stand on a hub a little taller than the blades.
    const double margin = open ? 0.15 * p.inletWidth : 0;
    const double base = open ? margin : td;
    auto height = [&](double r) {
        const double t = std::clamp((r - r1) / (R - r1), 0.0, 1.0);
        return p.inletWidth + (p.outletWidth - p.inletWidth) * t;
    };
    std::vector<std::vector<ProfilePt>> bodies; // the hub and discs, revolved
    if (open) {
        const double hh = p.inletWidth + 2 * margin;
        RotorParams q = p;
        q.nose = HubNose::None;
        bodies.push_back(hubProfile(q, 0, std::max(hh, p.hubLength)));
    } else {
        const double rb = p.bore / 2, top = td + p.hubLength;
        std::vector<ProfilePt> pr;
        if (rb > 0) pr = {{rb, 0}, {R, 0}, {R, td}, {rh, td}, {rh, top}, {rb, top}};
        else pr = {{0, 0}, {R, 0}, {R, td}, {rh, td}, {rh, top}, {0, top}};
        if (p.hubLength <= 0) {
            pr = rb > 0 ? std::vector<ProfilePt>{{rb, 0}, {R, 0}, {R, td}, {rb, td}}
                        : std::vector<ProfilePt>{{0, 0}, {R, 0}, {R, td}, {0, td}};
        }
        bodies.push_back(pr);
        if (closed) {
            // The front shroud, from the eye to the rim, with a short neck.
            const double ts = td, rEye = 0.92 * r1;
            // (its underside is the line the blades' tops follow, carried in to the eye)
            const double zi = td + p.inletWidth - (p.outletWidth - p.inletWidth) / (R - r1) * (r1 - rEye),
                         zo = td + p.outletWidth, neck = 0.3 * p.inletWidth;
            if (rh >= rEye - ts) return fail(err, "The hub must be narrower than the eye.");
            const std::vector<ProfilePt> sh = {{rEye, zi}, {R, zo}, {R, zo + ts}, {rEye + ts, zi + ts}, {rEye + ts, zi + ts + neck},
                                               {rEye, zi + ts + neck}};
            bodies.push_back(sh);
        }
    }
    Mesh blades;
    double wrap = 0;
    auto revolveAll = [&](Mesh& m, double phase) {
        for (const auto& b : bodies) revolve(m, b, N, phase);
    };
    auto addBlades = [&](double from, double offset) {
        for (int b = 0; b < p.blades; ++b) {
            const PlaneBlade pb = curvedBlade(p, from, rEnd, R, offset + 2 * kPi * b / p.blades, n);
            if (b == 0 && offset == 0) wrap = pb.wrap;
            std::vector<double> topA, topB;
            const double over = closed ? 0.5 * td : 0;
            for (size_t i = 0; i < pb.A.size(); ++i) {
                topA.push_back(base + height(pb.A[i].length()) + over);
                topB.push_back(base + height(pb.B[i].length()) + over);
            }
            prismBlade(blades, pb.A, pb.B, topA, topB, open ? margin : 0.5 * td, p.leftHand);
        }
    };
    addBlades(rStart, 0);
    if (p.splitters) addBlades(0.5 * (std::max(rStart, r1) + R), kPi / p.blades);
    blades.touch();
    Mesh acc = std::move(blades);
    if (!unite(acc, N, revolveAll, err)) return false;
    info.outletAngle = p.outletAngle;
    info.wrapAngle = wrap / kDeg;
    out = std::move(acc);
    return true;
}

bool buildRushton(const RotorParams& p, Mesh& out, std::string* err) {
    const double R = p.diameter / 2, rh = p.hubDiameter / 2, rb = p.bore / 2;
    if (p.blades < 2 || p.blades > 16) return fail(err, "Use 2 to 16 blades.");
    if (rh >= 0.45 * R) return fail(err, "The hub must be under 45% of the diameter.");
    if (!(p.bladeThickness > 0) || !(p.outletWidth > 0) || !(p.discThickness > 0))
        return fail(err, "The blades and the disc need a size.");
    const double W = p.outletWidth, td = p.discThickness, Rd = 0.75 * R, rIn = 0.5 * R;
    if (td >= W) return fail(err, "The disc must be thinner than the blades are high.");
    if (p.bladeThickness * p.blades > 0.8 * 2 * kPi * rIn) return fail(err, "The blades are too thick.");
    const double Hh = p.hubLength, zc = std::max(Hh, W) / 2;
    std::vector<ProfilePt> pr;
    const double r0 = rb > 0 ? rb : 0;
    pr = {{r0, zc - Hh / 2}, {rh, zc - Hh / 2}, {rh, zc - td / 2}, {Rd, zc - td / 2}, {Rd, zc + td / 2}, {rh, zc + td / 2},
          {rh, zc + Hh / 2}, {r0, zc + Hh / 2}};
    if (Hh <= td) pr = {{r0, zc - td / 2}, {Rd, zc - td / 2}, {Rd, zc + td / 2}, {r0, zc + td / 2}};
    Mesh blades;
    const double h = p.bladeThickness / 2;
    for (int b = 0; b < p.blades; ++b) {
        const double a = 2 * kPi * b / p.blades;
        const Vec2 d(std::cos(a), std::sin(a)), nrm(-d.y, d.x);
        const Vec2 a1 = d * R + nrm * h, b1 = d * R - nrm * h; // (the outer ends on the circle)
        const std::vector<Vec2> A = {d * rIn + nrm * h, a1 * (R / a1.length())}, B = {d * rIn - nrm * h, b1 * (R / b1.length())};
        prismBlade(blades, A, B, {zc + W / 2, zc + W / 2}, {zc + W / 2, zc + W / 2}, zc - W / 2, false);
    }
    blades.touch();
    Mesh acc = std::move(blades);
    if (!unite(acc, p.segments, [&](Mesh& m, double phase) { revolve(m, pr, p.segments, phase); }, err)) return false;
    out = std::move(acc);
    return true;
}

} // namespace

bool buildRotor(const RotorParams& p, Mesh& out, std::string* name, RotorInfo* infoOut, std::string* err) {
    if (!checkCommon(p, err)) return false;
    RotorInfo info;
    Mesh m;
    bool ok = false;
    if (rotorIsAxial(p.kind)) ok = buildAxial(p, m, info, err);
    else if (p.kind == RotorKind::RushtonTurbine) ok = buildRushton(p, m, err);
    else ok = buildCentrifugal(p, m, info, err);
    if (!ok) return false;
    if (m.aliveFaceCount() == 0) return fail(err, "Nothing to build.");
    if (!isSolid(m)) return fail(err, "Some parts are too small to model at this size: use fewer pieces or a larger size.");
    // Stand it on the ground.
    Vec3 mn, mx;
    bool any = false;
    m.bounds(mn, mx, any);
    if (!any) return fail(err, "Nothing to build.");
    for (Vertex& v : m.vertices)
        if (v.alive) v.p.z -= mn.z;
    m.touch();
    info.height = mx.z - mn.z;

    std::string label;
    if (p.kind == RotorKind::CentrifugalImpeller)
        label = p.shroud == ImpellerShroud::Open       ? "Open Impeller"
                : p.shroud == ImpellerShroud::SemiOpen ? "Semi-open Impeller"
                                                       : "Closed Impeller";
    else label = rotorKindName(p.kind);
    label += " " + std::to_string(p.blades) + "×Ø" + fmtMM(p.diameter);
    if (p.kind == RotorKind::PitchedBladeTurbine) label += " " + fmtNum(p.bladeAngle) + "°";
    else if (rotorIsAxial(p.kind)) label += " P" + fmtMM(p.pitch);
    if (p.kind == RotorKind::CentrifugalImpeller && p.splitters) label += " +splitters";
    if (p.ducted && rotorIsAxial(p.kind)) label += " ducted";
    if (p.leftHand && p.kind != RotorKind::RushtonTurbine) label += " LH";
    if (name) *name = label;
    if (infoOut) *infoOut = info;
    out = std::move(m);
    return true;
}

} // namespace animus
