// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - Make Gears from Selected (see GearAdapt.h).
#include "GearAdapt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>

namespace animus {

namespace {

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

std::string mm(double meters) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g mm", std::round(meters * 1e5) / 100);
    return buf;
}

double wrapAngle(double a) {
    a = std::fmod(a, 2 * kPi);
    if (a > kPi) a -= 2 * kPi;
    if (a <= -kPi) a += 2 * kPi;
    return a;
}

} // namespace

bool findRoundShape(const Mesh& m, RoundShape& out, std::string* why) {
    const std::string notRound = "is not a plain cylinder or tube (a circle pushed/pulled, with or without a hole through it)";
    std::vector<Vec3> pts;
    std::vector<char> used(m.vertices.size(), 0);
    std::vector<Vec3> normals;
    for (Id f = 0; f < (Id)m.faces.size(); ++f) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        for (Id v : m.faceVertices(f)) used[v] = 1;
        bool known = false;
        for (const Vec3& n : normals) known = known || std::fabs(n.dot(F.normal)) > 1 - 1e-9;
        if (!known && normals.size() < 400) normals.push_back(F.normal);
    }
    for (Id v = 0; v < (Id)m.vertices.size(); ++v)
        if (used[v]) pts.push_back(m.vertices[v].p);
    if (pts.size() < 16 || normals.empty()) return fail(why, notRound);
    for (const Vec3& a : normals) {
        // Every face an end (square to a) or a side (along a).
        bool ok = true;
        for (const Face& F : m.faces) {
            if (!F.alive) continue;
            const double d = std::fabs(F.normal.dot(a));
            if (d < 1e-4 || d > 1 - 1e-6) continue;
            ok = false;
            break;
        }
        if (!ok) continue;
        const Vec3 u = anyPerpendicular(a), v = a.cross(u);
        double hmin = 1e300, hmax = -1e300;
        Vec2 c(0, 0);
        for (const Vec3& p : pts) {
            const double h = p.dot(a);
            hmin = std::min(hmin, h);
            hmax = std::max(hmax, h);
            c = c + Vec2(p.dot(u), p.dot(v));
        }
        c = c * (1.0 / pts.size());
        const double len = hmax - hmin;
        if (!(len > 1e-6)) continue;
        const double ht = 1e-7 + 1e-6 * len;
        double R = 0;
        for (const Vec3& p : pts) {
            const double h = p.dot(a);
            if (std::fabs(h - hmin) > ht && std::fabs(h - hmax) > ht) ok = false;
            R = std::max(R, (Vec2(p.dot(u), p.dot(v)) - c).length());
        }
        if (!ok || !(R > 1e-6)) continue;
        const double rt = 1e-7 + 1e-5 * R;
        int outer = 0, inner = 0;
        double rb = -1;
        Vec3 first;
        for (const Vec3& p : pts) {
            const double r = (Vec2(p.dot(u), p.dot(v)) - c).length();
            if (std::fabs(r - R) <= rt) {
                if (!outer) first = p;
                ++outer;
            } else if (rb < 0 || std::fabs(r - rb) <= rt) {
                rb = rb < 0 ? r : rb;
                ++inner;
            } else {
                ok = false;
            }
        }
        if (!ok || outer < 16) continue; // at least an octagon at each end
        if (inner && (inner < 12 || rb < 1e-6)) continue;
        out = RoundShape();
        out.axis = a;
        out.base = u * c.x + v * c.y + a * hmin;
        out.length = len;
        out.radius = R;
        out.bore = inner ? rb : 0;
        out.sides = outer / 2;
        // Tooth 0 points at a corner of the old outline, so the teeth keep to how it was turned.
        const Vec3 off = first - a * first.dot(a) - (u * c.x + v * c.y);
        out.ref = off.length() > 1e-9 ? off.normalized() : u;
        return true;
    }
    return fail(why, notRound);
}

namespace {

struct Eval {
    bool ok = false;
    int minTeeth = 0;
    double maxMove = 0;
    std::string problem;
};

int teethFor(double radius, double m) { return (int)std::lround(2 * radius / m); }

// ISO 2904 trapezoidal threads: the pitch for a diameter (meters); under 8 mm about a fifth of it.
double trapezoidPitch(double d) {
    static const double table[][2] = {{8, 1.5}, {9, 2},  {11, 2},  {12, 3},  {14, 3},  {16, 4},  {20, 4},  {22, 5},
                                      {28, 5},  {30, 6}, {36, 6},  {40, 7},  {44, 7},  {46, 8},  {52, 8},  {55, 9},
                                      {60, 9},  {65, 10}, {80, 10}, {85, 12}, {110, 12}, {120, 14}, {140, 14}};
    const double dmm = d * 1000;
    if (dmm < 8) return std::max(0.5, std::round(dmm / 5 / 0.5) * 0.5) * 0.001;
    double p = 1.5;
    for (const auto& r : table)
        if (dmm >= r[0] - 1e-9) p = r[1];
    return p * 0.001;
}

struct Frame {
    Vec3 U, V;
    explicit Frame(const Vec3& axis) : U(anyPerpendicular(axis)), V(axis.cross(U)) {}
    double angle(const Vec3& d) const { return std::atan2(d.dot(V), d.dot(U)); }
};

// Closest points of two lines: s along a, t along b.
bool closest(const Vec3& pa, const Vec3& A, const Vec3& pb, const Vec3& B, double& s, double& t) {
    const Vec3 w = pa - pb;
    const double b = A.dot(B), d = A.dot(w), e = B.dot(w), den = 1 - b * b;
    if (den < 1e-12) return false;
    s = (b * e - d) / den;
    t = (e - b * d) / den;
    return true;
}

double deg(double r) { return r * 180 / kPi; }
double rad(double d) { return d * kPi / 180; }

} // namespace

const char* gearRoleName(GearRole r) {
    switch (r) {
    case GearRole::Auto: return "auto";
    case GearRole::Gear: return "gear";
    case GearRole::Worm: return "worm";
    case GearRole::WormWheel: return "wheel";
    case GearRole::LeadScrew: return "leadscrew";
    case GearRole::Leave: return "leave";
    }
    return "auto";
}

bool gearRoleFromName(const std::string& s, GearRole& r) {
    for (GearRole x : {GearRole::Auto, GearRole::Gear, GearRole::Worm, GearRole::WormWheel, GearRole::LeadScrew, GearRole::Leave})
        if (s == gearRoleName(x)) {
            r = x;
            return true;
        }
    if (s == "wormwheel") return r = GearRole::WormWheel, true;
    if (s == "lead screw" || s == "actuator") return r = GearRole::LeadScrew, true;
    return false;
}

bool planGears(const ModelState& st, const std::set<Id>& instances, const GearUpOptions& o, GearUpPlan& plan, std::string* err) {
    plan = GearUpPlan();
    const double k = o.depth;
    if (!(k >= 0.2 && k <= 1.5)) return fail(err, "Use a tooth depth of 20 % to 150 % of the standard.");
    if (!(o.pressureAngle >= 10 && o.pressureAngle <= 35)) return fail(err, "Use a pressure angle of 10° to 35°.");
    if (o.module < 0) return fail(err, "The tooth size must be above zero.");
    if (o.backlash < 0) return fail(err, "The backlash cannot be negative.");
    if (!(o.helixAngle >= 0 && o.helixAngle <= 45)) return fail(err, "Use a slant (helix angle) of 0° to 45°.");
    if (o.wormStarts < 1 || o.wormStarts > 8) return fail(err, "A worm has 1 to 8 starts.");
    if (o.leadStarts < 1 || o.leadStarts > 8) return fail(err, "A lead screw has 1 to 8 starts.");
    if (o.leadPitch < 0) return fail(err, "The lead screw's pitch must be above zero.");
    const int hand = o.leftHand ? -1 : 1;

    // ---- the parts -------------------------------------------------------------------------------------------
    std::map<Id, std::pair<bool, RoundShape>> shapes;
    std::map<Id, std::string> whyNot;
    for (Id i : instances) {
        if (i < 0 || i >= (Id)st.instances.size() || !st.instances[i].alive) continue;
        const Instance& in = st.instances[i];
        if (in.def < 0 || in.def >= (Id)st.defs.size()) continue;
        GearUpPart P;
        P.instance = i;
        P.def = in.def;
        P.name = st.defs[in.def].name;
        if (auto r = o.roles.find(i); r != o.roles.end()) P.asked = r->second;
        auto it = shapes.find(in.def);
        if (it == shapes.end()) {
            RoundShape s;
            std::string why;
            bool ok = findRoundShape(st.defs[in.def].mesh, s, &why);
            for (const Instance& c : st.instances)
                if (ok && c.alive && c.parent == in.def) {
                    ok = false;
                    why = "has other parts inside it";
                }
            it = shapes.emplace(in.def, std::make_pair(ok, s)).first;
            whyNot[in.def] = why;
        }
        P.round = it->second.first;
        P.why = whyNot[in.def];
        if (P.round) {
            P.shape = it->second.second;
            const Vec3 ax = in.xf.transformDir(P.shape.axis);
            const double su = in.xf.transformDir(P.shape.ref).length(),
                         sv = in.xf.transformDir(P.shape.axis.cross(P.shape.ref)).length();
            if (std::fabs(su - sv) > 1e-6 * std::max(su, sv) || !(ax.length() > 1e-12)) {
                P.round = false;
                P.why = "is stretched more one way than the other across its axis";
            } else {
                P.scale = su;
                P.axialScale = ax.length() / P.shape.axis.length();
                P.mirrored = in.xf.det3() < 0;
                P.base = in.xf.transformPoint(P.shape.base);
                P.axis = ax.normalized();
                P.radius = P.shape.radius * su;
                P.length = P.shape.length * P.axialScale;
            }
        }
        // Copies of one definition must be the same size, and have one role, to share its teeth.
        for (const GearUpPart& q : plan.parts)
            if (P.round && q.round && q.def == P.def) {
                if (std::fabs(q.scale - P.scale) > 1e-6 * q.scale) {
                    P.round = false;
                    P.why = "is a copy of " + q.name + " scaled to another size (Make Unique first)";
                } else if (P.asked != q.asked && P.asked != GearRole::Auto && q.asked != GearRole::Auto) {
                    P.round = false;
                    P.why = "is a copy of " + q.name + " given another role (Make Unique first)";
                }
            }
        plan.parts.push_back(P);
    }
    const int n = (int)plan.parts.size();
    // Copies left on Auto take the role given to another copy.
    for (GearUpPart& P : plan.parts)
        if (P.asked == GearRole::Auto)
            for (const GearUpPart& Q : plan.parts)
                if (Q.def == P.def && Q.asked != GearRole::Auto && Q.asked != GearRole::Leave) P.asked = Q.asked;
    auto active = [&](const GearUpPart& P) { return P.round && P.asked != GearRole::Leave; };
    int roundCount = 0, screws = 0;
    for (const GearUpPart& P : plan.parts) {
        roundCount += active(P);
        screws += active(P) && P.asked == GearRole::LeadScrew;
    }
    if (plan.parts.empty() || (plan.parts.size() < 2 && !screws))
        return fail(err, "Select two or more round parts (components) that touch.");
    if (roundCount < 2 && !screws) {
        for (const GearUpPart& P : plan.parts)
            if (!P.round) return fail(err, P.name + " " + P.why + ".");
        return fail(err, "Select two or more round parts that touch.");
    }

    // ---- which touch ---------------------------------------------------------------------------------------
    std::vector<std::vector<int>> adj(n);
    std::vector<std::string> nearMiss, roleNotes;
    auto slim = [](const GearUpPart& P) { return P.length / P.radius; };
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b) {
            const GearUpPart &A = plan.parts[a], &B = plan.parts[b];
            if (!active(A) || !active(B)) continue;
            const double sum = A.radius + B.radius, smaller = std::min(A.radius, B.radius);
            const double c = std::fabs(A.axis.dot(B.axis));
            GearUpPair pr;
            if (c >= std::cos(rad(1))) {
                const Vec3 w = B.base - A.base;
                const double d = (w - A.axis * w.dot(A.axis)).length();
                // Side by side along the axis?
                const double s0 = w.dot(A.axis), s1 = (B.base + B.axis * B.length - A.base).dot(A.axis);
                const double lo = std::max(0.0, std::min(s0, s1)), hi = std::min(A.length, std::max(s0, s1));
                if (hi - lo <= 1e-6) continue;
                if (d < std::max(A.radius, B.radius)) continue; // one inside the other
                if (std::fabs(d - sum) > o.reach * smaller) {
                    if (std::fabs(d - sum) < 3 * o.reach * smaller)
                        nearMiss.push_back(A.name + " and " + B.name + " are " + mm(std::fabs(d - sum)) +
                                           (d > sum ? " apart" : " into each other") + ": too far off to count as touching.");
                    continue;
                }
                pr.a = a;
                pr.b = b;
                pr.distance = d;
            } else if (c <= std::sin(rad(1))) {
                // At right angles: a worm and its wheel, if one's side meets the other's rim.
                double s, t;
                if (!closest(A.base, A.axis, B.base, B.axis, s, t)) continue;
                if (s < -B.radius || s > A.length + B.radius || t < -A.radius || t > B.length + A.radius) continue;
                const double d = ((A.base + A.axis * s) - (B.base + B.axis * t)).length();
                if (std::fabs(d - sum) > o.reach * smaller) {
                    if (std::fabs(d - sum) < 3 * o.reach * smaller)
                        nearMiss.push_back(A.name + " and " + B.name + " are " + mm(std::fabs(d - sum)) +
                                           (d > sum ? " apart" : " into each other") + ": too far off to count as touching.");
                    continue;
                }
                auto is = [](const GearUpPart& P, GearRole r) { return P.asked == r; };
                int worm = -1;
                const std::string both = A.name + " and " + B.name + " meet at right angles";
                if (is(A, GearRole::LeadScrew) || is(B, GearRole::LeadScrew)) {
                    roleNotes.push_back(both + ": only gears on parallel axes turn a lead screw, so they are left apart.");
                    continue;
                }
                if ((is(A, GearRole::Worm) && is(B, GearRole::Worm)) || (is(A, GearRole::WormWheel) && is(B, GearRole::WormWheel))) {
                    roleNotes.push_back(both + " but have the same role: make one the worm and the other its wheel.");
                    continue;
                }
                if (is(A, GearRole::Worm) || is(B, GearRole::WormWheel)) worm = a;
                else if (is(B, GearRole::Worm) || is(A, GearRole::WormWheel)) worm = b;
                else if (is(A, GearRole::Gear) && is(B, GearRole::Gear)) {
                    roleNotes.push_back(both + ": gears cannot mesh that way. Make one of them a worm.");
                    continue;
                } else if (is(A, GearRole::Gear)) worm = b;
                else if (is(B, GearRole::Gear)) worm = a;
                else worm = slim(A) >= slim(B) ? a : b;
                pr.a = worm;
                pr.b = worm == a ? b : a;
                pr.distance = d;
                pr.worm = true;
            } else
                continue;
            plan.pairs.push_back(pr);
            adj[a].push_back((int)plan.pairs.size() - 1);
            adj[b].push_back((int)plan.pairs.size() - 1);
        }
    if (plan.pairs.empty() && !screws) {
        std::string e = "None of the selected round parts touch: side by side on parallel axes (gears), or a rod's side "
                        "on a disc's rim at right angles (a worm and its wheel).";
        if (!roleNotes.empty()) e = roleNotes.front();
        else if (!nearMiss.empty()) e += " " + nearMiss.front();
        return fail(err, e);
    }
    // Groups: the parts each touching set joins; a lead screw on its own is a group too.
    int groups = 0;
    for (int s = 0; s < n; ++s) {
        GearUpPart& S = plan.parts[s];
        if (S.group >= 0 || !active(S) || (adj[s].empty() && S.asked != GearRole::LeadScrew)) continue;
        std::deque<int> q{s};
        S.group = groups;
        while (!q.empty()) {
            const int a = q.front();
            q.pop_front();
            for (int e : adj[a]) {
                const int b = plan.pairs[e].a == a ? plan.pairs[e].b : plan.pairs[e].a;
                if (plan.parts[b].group < 0) {
                    plan.parts[b].group = groups;
                    q.push_back(b);
                }
            }
        }
        ++groups;
    }
    // What each becomes.
    std::vector<char> isWorm(n, 0), isWheel(n, 0), hasParallel(n, 0);
    for (const GearUpPair& pr : plan.pairs) {
        if (pr.worm) {
            isWorm[pr.a] = 1;
            isWheel[pr.b] = 1;
        } else
            hasParallel[pr.a] = hasParallel[pr.b] = 1;
    }
    for (int i = 0; i < n; ++i) {
        GearUpPart& P = plan.parts[i];
        if (!active(P)) {
            P.role = GearRole::Leave;
            continue;
        }
        if (P.group < 0) {
            P.role = GearRole::Leave;
            continue;
        }
        if (P.asked == GearRole::LeadScrew) P.role = GearRole::LeadScrew;
        else if (isWorm[i]) P.role = GearRole::Worm;
        else if (isWheel[i]) P.role = GearRole::WormWheel;
        else P.role = GearRole::Gear;
        if (P.asked == GearRole::Worm && !isWorm[i])
            roleNotes.push_back(P.name + " was made a worm, but no wheel meets it at right angles: it becomes a gear.");
        if (P.asked == GearRole::WormWheel && !isWheel[i])
            roleNotes.push_back(P.name + " was made a worm wheel, but no worm meets it at right angles: it becomes a gear.");
    }
    // Gear teeth on: parts meeting gears side by side, and wheels.
    auto toothed = [&](int i) { return plan.parts[i].group >= 0 && (hasParallel[i] || isWheel[i]); };

    // Lead screws: their thread does not depend on the tooth size.
    for (GearUpPart& P : plan.parts) {
        if (P.role != GearRole::LeadScrew) continue;
        P.starts = o.leadStarts;
        P.pitch = o.leadPitch > 0 ? o.leadPitch : trapezoidPitch(2 * P.radius);
        P.lead = P.starts * P.pitch;
        const double root = P.radius - 0.5 * P.pitch;
        if (root < 0.3 * P.radius) return fail(err, P.name + " is too thin for a thread of " + mm(P.pitch) + " pitch: use a finer one.");
        if (P.shape.bore * P.scale > root - 0.1 * P.pitch)
            return fail(err, "The hole in " + P.name + " is too big for its thread: it would cut into it.");
    }

    // ---- the tooth size ------------------------------------------------------------------------------------
    bool needModule = false;
    for (int i = 0; i < n; ++i) needModule |= toothed(i) || isWorm[i];
    auto evaluate = [&](double m) {
        Eval E;
        E.ok = true;
        E.minTeeth = 1 << 30;
        for (int i = 0; i < n; ++i) {
            const GearUpPart& P = plan.parts[i];
            if (toothed(i)) {
                const int z = teethFor(P.radius, m);
                E.minTeeth = std::min(E.minTeeth, z);
                if (z < 6) {
                    E.ok = false;
                    E.problem = "Teeth this size are too big for " + P.name + ": it would get under 6.";
                    return E;
                }
                if (z > 1000) {
                    E.ok = false;
                    E.problem = "Teeth this size are too small for " + P.name + ": over 1000 of them.";
                    return E;
                }
                const double rf = z * m / 2 - 1.25 * k * m, bore = P.shape.bore * P.scale;
                if (bore > 0 && bore > rf - 0.5 * k * m) {
                    E.ok = false;
                    E.problem = "The hole in " + P.name + " is too big for teeth this size: they would cut into it.";
                    return E;
                }
            }
            if (isWorm[i]) {
                // (a worm is best 8 or more tooth sizes across: it counts as 12 teeth there, for picking a size)
                E.minTeeth = std::min(E.minTeeth, int(std::floor(2 * P.radius / m * 1.5 + 1e-9)));
                const double rf = P.radius - 1.25 * k * m, bore = P.shape.bore * P.scale;
                if (rf < 0.4 * P.radius || (bore > 0 && bore > rf - 0.5 * k * m)) {
                    E.ok = false;
                    E.problem = "Teeth this size are too big for the worm " + P.name + ": its thread would be too deep.";
                    return E;
                }
                if (o.wormStarts * m / (2 * P.radius) > std::tan(rad(45))) {
                    E.ok = false;
                    E.problem = "The worm " + P.name + " is too thin for teeth this size and " + std::to_string(o.wormStarts) + " starts.";
                    return E;
                }
            }
        }
        for (const GearUpPair& pr : plan.pairs) {
            const GearUpPart &A = plan.parts[pr.a], &B = plan.parts[pr.b];
            const double D = pr.worm ? A.radius + m * teethFor(B.radius, m) / 2 : m * (teethFor(A.radius, m) + teethFor(B.radius, m)) / 2;
            E.maxMove = std::max(E.maxMove, std::fabs(D - pr.distance));
        }
        return E;
    };
    double m = 0;
    if (needModule) {
        double smallestR = 1e300;
        for (int i = 0; i < n; ++i)
            if (toothed(i) || isWorm[i]) smallestR = std::min(smallestR, plan.parts[i].radius);
        const double exact = 1e-5;
        std::vector<std::pair<double, Eval>> evals;
        for (double mmod : standardModules()) {
            const double mm_ = mmod * 0.001;
            const Eval E = evaluate(mm_);
            evals.push_back({mm_, E});
            if (!E.ok) continue;
            plan.possible.push_back(mm_);
            if (E.maxMove < exact) plan.fitting.push_back(mm_);
        }
        m = o.module;
        if (m <= 0) {
            for (int minT : {12, 8, 6}) {
                for (auto it = evals.rbegin(); it != evals.rend() && m <= 0; ++it)
                    if (it->second.ok && it->second.minTeeth >= minT && it->second.maxMove < exact) m = it->first;
                for (auto it = evals.rbegin(); it != evals.rend() && m <= 0; ++it)
                    if (it->second.ok && it->second.minTeeth >= minT && it->second.maxMove <= 0.05 * smallestR) m = it->first;
                if (m > 0) break;
            }
            if (m <= 0 && !plan.possible.empty()) m = plan.possible.front();
            if (m <= 0) return fail(err, "No standard tooth size suits these parts. Type one in the engineering settings.");
        }
        const Eval E = evaluate(m);
        if (!E.ok) return fail(err, E.problem);
    }
    plan.module = m;

    for (int i = 0; i < n; ++i) {
        GearUpPart& P = plan.parts[i];
        if (toothed(i)) {
            P.teeth = teethFor(P.radius, m);
            P.pitchRadius = P.teeth * m / 2;
        }
        if (isWorm[i]) {
            P.starts = o.wormStarts;
            P.pitch = kPi * m;
            P.lead = P.starts * P.pitch;
            P.leadAngle = deg(std::atan(P.starts * m / (2 * P.radius)));
            if (!toothed(i)) P.pitchRadius = P.radius;
        }
    }

    // Slanted teeth: gears side by side take turns, right hand and left hand.
    std::vector<int> side(n, 0);
    for (int s = 0; s < n; ++s) {
        if (side[s] || !hasParallel[s] || plan.parts[s].group < 0) continue;
        side[s] = 1;
        std::deque<int> q{s};
        while (!q.empty()) {
            const int a = q.front();
            q.pop_front();
            for (int e : adj[a]) {
                if (plan.pairs[e].worm) continue;
                const int b = plan.pairs[e].a == a ? plan.pairs[e].b : plan.pairs[e].a;
                if (!side[b]) {
                    side[b] = -side[a];
                    q.push_back(b);
                }
            }
        }
    }
    // The slant (model, degrees) of a part's teeth where it meets pair e.
    auto slant = [&](int i, const GearUpPair& pr) {
        if (pr.worm) return hand * plan.parts[pr.a].leadAngle;
        return side[i] * o.helixAngle;
    };
    // Turn per length along its axis of those teeth.
    auto twist = [&](int i, const GearUpPair& pr) {
        const GearUpPart& P = plan.parts[i];
        return std::tan(rad(slant(i, pr))) / P.pitchRadius;
    };

    // ---- where each goes, and how it turns -----------------------------------------------------------------
    const double exact = 1e-5;
    std::vector<char> placed(n, 0);
    std::vector<char> treeEdge(plan.pairs.size(), 0);
    auto baseAngle = [&](const GearUpPart& P, const Frame& F) {
        return F.angle(st.instances[P.instance].xf.transformDir(P.shape.ref));
    };
    // A worm pair now: the contact, from the wheel's axis to the worm's.
    struct WormGeo {
        double d, x, s; // distance; along the worm, along the wheel (from their bases)
        Vec3 dir;       // unit, from the wheel's axis to the worm's
    };
    auto wormGeo = [&](const GearUpPart& W, const GearUpPart& H) {
        WormGeo g;
        double s, t;
        closest(W.base + W.move, W.axis, H.base + H.move, H.axis, s, t);
        const Vec3 d = (W.base + W.move + W.axis * s) - (H.base + H.move + H.axis * t);
        g.d = d.length();
        g.dir = g.d > 1e-12 ? d * (1 / g.d) : anyPerpendicular(H.axis);
        g.x = s;
        g.s = t;
        return g;
    };
    // Where along the worm (from its base) the middle of a groove is, nearest x, on its side facing the wheel.
    auto groove = [&](const GearUpPart& W, const WormGeo& g, double x) {
        const Frame F(W.axis);
        ThreadForm t;
        t.pitch = W.pitch;
        t.depth = 2.25 * k * m;
        t.flankAngle = o.pressureAngle;
        t.pitchLine = 1.25 / 2.25;
        const double th = F.angle(g.dir * -1.0);
        const double x0 = threadGapCentre(t) * W.pitch + hand * W.lead * (th - baseAngle(W, F) - W.turn) / (2 * kPi);
        return x - std::remainder(x - x0, W.pitch);
    };
    // The angle (about the wheel's axis) of its tooth nearest the worm, at the worm's crossing.
    auto wheelTooth = [&](const GearUpPart& H, const GearUpPair& pr, const WormGeo& g, double& thDir) {
        const Frame F(H.axis);
        thDir = F.angle(g.dir);
        const int hi = int(&H - plan.parts.data());
        const double phi = baseAngle(H, F) + H.turn + twist(hi, pr) * g.s;
        return thDir - std::remainder(thDir - phi, 2 * kPi / H.teeth);
    };
    for (int gi = 0; gi < groups; ++gi) {
        int anchor = -1;
        for (int i = 0; i < n; ++i)
            if (plan.parts[i].group == gi && (anchor < 0 || plan.parts[i].teeth > plan.parts[anchor].teeth)) anchor = i;
        plan.parts[anchor].anchor = true;
        placed[anchor] = 1;
        std::deque<int> q{anchor};
        while (!q.empty()) {
            const int a = q.front();
            q.pop_front();
            for (int e : adj[a]) {
                const GearUpPair& pr = plan.pairs[e];
                const int b = pr.a == a ? pr.b : pr.a;
                if (placed[b]) continue;
                placed[b] = 1;
                treeEdge[e] = 1;
                q.push_back(b);
                GearUpPart &P = plan.parts[a], &Q = plan.parts[b];
                Q.driver = a;
                if (!pr.worm) {
                    const Vec3 axis = P.axis;
                    const Frame F(axis);
                    auto sense = [&](const GearUpPart& X) { return X.axis.dot(axis) > 0 ? 1.0 : -1.0; };
                    const Vec3 w = Q.base - (P.base + P.move);
                    const Vec3 perp = w - axis * w.dot(axis);
                    const double d = perp.length();
                    const Vec3 dir = perp * (1 / d);
                    const double D = m * (P.teeth + Q.teeth) / 2;
                    Q.move = dir * (D - d);
                    Q.speed = -P.speed * P.teeth / Q.teeth * sense(Q);
                    // Q's tooth sits in a gap of P where they touch, half way along where they overlap.
                    const double sP = P.base.dot(axis), sQ = Q.base.dot(axis);
                    const double q0 = sQ, q1 = (Q.base + Q.axis * Q.length).dot(axis);
                    const double lo = std::max(sP, std::min(q0, q1)), hi = std::min(sP + P.length, std::max(q0, q1));
                    const double sm = (lo + hi) / 2;
                    const double th = F.angle(dir);
                    const double phiP = baseAngle(P, F) + sense(P) * P.turn + twist(a, pr) * (sm - sP);
                    const double tP = (th - phiP) * P.teeth / (2 * kPi);
                    const double tQ = 0.5 - tP;
                    const double target = th + kPi - 2 * kPi * tQ / Q.teeth;
                    const double phiQ = baseAngle(Q, F) + twist(b, pr) * (sm - sQ);
                    Q.turn = sense(Q) * std::remainder(wrapAngle(target - phiQ), 2 * kPi / Q.teeth);
                } else {
                    const bool wormNew = b == pr.a;
                    GearUpPart &W = plan.parts[pr.a], &H = plan.parts[pr.b];
                    const int hi = pr.b;
                    WormGeo g = wormGeo(W, H);
                    const double D = W.radius + m * H.teeth / 2;
                    if (wormNew) W.move = g.dir * (D - g.d);
                    else H.move = g.dir * (g.d - D);
                    g = wormGeo(W, H);
                    const Frame FH(H.axis);
                    const double st_ = H.axis.cross(g.dir).dot(W.axis) > 0 ? 1 : -1; // the wheel's turning way, along the worm
                    if (wormNew) {
                        double thDir;
                        const double tooth = wheelTooth(H, pr, g, thDir);
                        const double xTarget = g.x - (thDir - tooth) * H.pitchRadius * st_;
                        // Turning the worm by ψ moves its grooves -hand·lead·ψ/2π along it.
                        const double shift = groove(W, g, xTarget) - xTarget;
                        W.turn = std::remainder(2 * kPi * shift / (hand * W.lead), 2 * kPi / W.starts);
                        W.speed = -H.speed * H.teeth * st_ / (hand * W.starts);
                    } else {
                        const double xg = groove(W, g, g.x);
                        const double delta = (g.x - xg) / (H.pitchRadius * st_);
                        const double thDir = FH.angle(g.dir);
                        const double phi = baseAngle(H, FH) + twist(hi, pr) * g.s;
                        H.turn = std::remainder(wrapAngle(thDir - delta - phi), 2 * kPi / H.teeth);
                        H.speed = -hand * W.starts * W.speed / (H.teeth * st_);
                    }
                }
            }
        }
    }
    // Pairs closing a loop: can both ends still mesh?
    for (size_t e = 0; e < plan.pairs.size(); ++e) {
        GearUpPair& pr = plan.pairs[e];
        GearUpPart &P = plan.parts[pr.a], &Q = plan.parts[pr.b];
        pr.target = pr.worm ? P.radius + m * Q.teeth / 2 : m * (P.teeth + Q.teeth) / 2;
        if (treeEdge[e]) continue;
        if (pr.worm) {
            const WormGeo g = wormGeo(P, Q);
            double thDir;
            const double tooth = wheelTooth(Q, pr, g, thDir);
            const double st_ = Q.axis.cross(g.dir).dot(P.axis) > 0 ? 1 : -1;
            const double xt = g.x - (thDir - tooth) * Q.pitchRadius * st_;
            const bool speedOk = std::fabs(Q.speed + hand * P.starts * P.speed / (Q.teeth * st_)) < 1e-9 * (std::fabs(Q.speed) + 1);
            if (std::fabs(g.d - pr.target) > exact) {
                pr.meshes = false;
                plan.notes.push_back(P.name + " and " + Q.name + " end up " + mm(std::fabs(g.d - pr.target)) +
                                     (g.d > pr.target ? " too far apart" : " too close") +
                                     " to mesh: they close a loop that does not fit this tooth size.");
            } else if (std::fabs(groove(P, g, xt) - xt) > 0.02 * P.pitch) {
                pr.meshes = false;
                plan.notes.push_back(P.name + " and " + Q.name + " close a loop whose teeth cannot all sit in the worm's grooves.");
            } else if (!speedOk) {
                pr.meshes = false;
                plan.notes.push_back(P.name + " and " + Q.name + " close a loop that would have to turn both ways at once: it locks.");
            }
            continue;
        }
        const Vec3 axis = P.axis;
        const Frame F(axis);
        auto sense = [&](const GearUpPart& X) { return X.axis.dot(axis) > 0 ? 1.0 : -1.0; };
        const Vec3 w = (Q.base + Q.move) - (P.base + P.move);
        const Vec3 perp = w - axis * w.dot(axis);
        const double d = perp.length();
        const double th = F.angle(perp);
        const double sP = P.base.dot(axis), sQ = Q.base.dot(axis);
        const double q0 = sQ, q1 = (Q.base + Q.axis * Q.length).dot(axis);
        const double sm = (std::max(sP, std::min(q0, q1)) + std::min(sP + P.length, std::max(q0, q1))) / 2;
        const double tP = (th - baseAngle(P, F) - sense(P) * P.turn - twist(pr.a, pr) * (sm - sP)) * P.teeth / (2 * kPi);
        const double tQ = (th + kPi - baseAngle(Q, F) - sense(Q) * Q.turn - twist(pr.b, pr) * (sm - sQ)) * Q.teeth / (2 * kPi);
        double frac = tP + tQ - 0.5;
        frac -= std::round(frac);
        const bool speedOk =
            std::fabs(P.speed * P.teeth + sense(Q) * Q.speed * Q.teeth) < 1e-9 * (std::fabs(P.speed) * P.teeth + 1);
        if (std::fabs(d - pr.target) > exact) {
            pr.meshes = false;
            plan.notes.push_back(P.name + " and " + Q.name + " end up " + mm(std::fabs(d - pr.target)) +
                                 (d > pr.target ? " too far apart" : " too close") +
                                 " to mesh: they close a loop of gears that does not fit this tooth size.");
        } else if (std::fabs(frac) > 0.02) {
            pr.meshes = false;
            plan.notes.push_back(P.name + " and " + Q.name + " close a loop of gears whose teeth cannot all sit in gaps.");
        } else if (!speedOk) {
            pr.meshes = false;
            plan.notes.push_back(P.name + " and " + Q.name + " close a loop that would have to turn both ways at once: it locks.");
        } else if (o.helixAngle > 0 && side[pr.a] == side[pr.b]) {
            pr.meshes = false;
            plan.notes.push_back(P.name + " and " + Q.name + " close a loop of an odd number of gears: their slanted teeth "
                                 "cannot all mesh. Use straight teeth.");
        }
    }

    // ---- where along each part the teeth and threads go ----------------------------------------------------
    struct Band {
        double z0, z1;
        bool worm;
        double helix; // model
        int prio;     // 0 worm thread, 1 a wheel's teeth, 2 gear teeth
        int with;
    };
    std::vector<std::vector<Band>> bandsOf(n);
    for (size_t e = 0; e < plan.pairs.size(); ++e) {
        const GearUpPair& pr = plan.pairs[e];
        for (int i : {pr.a, pr.b}) {
            GearUpPart& P = plan.parts[i];
            const int j = i == pr.a ? pr.b : pr.a;
            const GearUpPart& Q = plan.parts[j];
            const double a = P.axialScale;
            double lo, hi;
            Band B{};
            B.with = j;
            if (!pr.worm) {
                const double s0 = (Q.base - P.base).dot(P.axis), s1 = (Q.base + Q.axis * Q.length - P.base).dot(P.axis);
                lo = std::min(s0, s1) - m;
                hi = std::max(s0, s1) + m;
                B.helix = slant(i, pr);
                B.prio = 2;
            } else {
                const WormGeo g = wormGeo(plan.parts[pr.a], plan.parts[pr.b]);
                if (i == pr.a) { // the worm: its thread wherever the wheel's teeth reach, and a pitch more
                    const double reach = Q.pitchRadius + k * m + P.pitch;
                    lo = g.x - reach;
                    hi = g.x + reach;
                    B.worm = true;
                    B.prio = 0;
                } else {         // the wheel: its teeth across the worm
                    const double reach = Q.radius + k * m;
                    lo = g.s - reach;
                    hi = g.s + reach;
                    B.helix = slant(i, pr);
                    B.prio = 1;
                }
            }
            lo = std::max(0.0, lo);
            hi = std::min(P.length, hi);
            if (hi - lo <= 1e-7) continue;
            B.z0 = lo / a;
            B.z1 = hi / a;
            bandsOf[i].push_back(B);
        }
    }
    // All along, when asked, for parts with one kind of band (not lead screws: they are threaded wherever they have
    // no teeth, or they would be no lead screws).
    for (int i = 0; i < n; ++i) {
        auto& L = bandsOf[i];
        if (!o.wholeLength || L.empty() || plan.parts[i].role == GearRole::LeadScrew) continue;
        bool same = true;
        for (const Band& B : L) same &= B.worm == L[0].worm && std::fabs(B.helix - L[0].helix) < 1e-9;
        if (!same) continue;
        Band B = L[0];
        B.z0 = 0;
        B.z1 = plan.parts[i].shape.length;
        L = {B};
    }
    // Copies of one definition share it: their bands together; where two kinds overlap, the worm's thread, then a
    // wheel's teeth, then other teeth.
    std::set<Id> done;
    for (int i = 0; i < n; ++i) {
        GearUpPart& P = plan.parts[i];
        if (P.group < 0 || done.count(P.def)) continue;
        done.insert(P.def);
        std::vector<Band> all;
        bool mirrorsDiffer = false;
        for (int j = 0; j < n; ++j)
            if (plan.parts[j].group >= 0 && plan.parts[j].def == P.def) {
                all.insert(all.end(), bandsOf[j].begin(), bandsOf[j].end());
                mirrorsDiffer |= plan.parts[j].mirrored != P.mirrored;
            }
        std::stable_sort(all.begin(), all.end(), [](const Band& x, const Band& y) { return x.prio < y.prio; });
        std::vector<Band> kept;
        bool clash = false;
        for (Band B : all) {
            // What of it is not taken yet.
            std::vector<Band> parts{B};
            for (const Band& K : kept) {
                std::vector<Band> next;
                for (const Band& X : parts) {
                    const bool sameKind = X.worm == K.worm && std::fabs(X.helix - K.helix) < 1e-9;
                    if (X.z1 <= K.z0 || X.z0 >= K.z1 || sameKind) {
                        next.push_back(X);
                        continue;
                    }
                    clash = true;
                    if (X.z0 < K.z0) {
                        Band L = X;
                        L.z1 = K.z0;
                        next.push_back(L);
                    }
                    if (X.z1 > K.z1) {
                        Band R = X;
                        R.z0 = K.z1;
                        next.push_back(R);
                    }
                }
                parts = next;
            }
            for (const Band& X : parts)
                if (X.z1 - X.z0 > 1e-7) kept.push_back(X);
        }
        std::sort(kept.begin(), kept.end(), [](const Band& x, const Band& y) { return x.z0 < y.z0; });
        std::vector<Band> merged;
        for (const Band& B : kept) {
            if (!merged.empty() && B.z0 <= merged.back().z1 + 1e-9 && B.worm == merged.back().worm &&
                std::fabs(B.helix - merged.back().helix) < 1e-9)
                merged.back().z1 = std::max(merged.back().z1, B.z1);
            else
                merged.push_back(B);
        }
        if (clash)
            plan.notes.push_back(P.name + " meets a worm and gears, or gears of two kinds, at the same place along it: "
                                 "there it gets the worm's (or the wheel's) teeth.");
        bool helical = false;
        for (const Band& B : merged) helical |= B.worm || B.helix != 0;
        if (mirrorsDiffer && (helical || P.role == GearRole::LeadScrew))
            plan.notes.push_back(P.name + " has mirrored copies: their threads and slanted teeth go the other way. Make Unique first.");

        // The definition's pieces, in its own size.
        const double su = P.scale, a = P.axialScale, mir = P.mirrored ? -1 : 1;
        const RoundShape& S = P.shape;
        std::vector<ShaftPiece> pieces;
        auto gap = [&](double z0, double z1) {
            if (z1 - z0 <= 1e-7) return;
            ShaftPiece c;
            c.z0 = z0;
            c.z1 = z1;
            if (P.role == GearRole::LeadScrew) {
                c.kind = ShaftPiece::Thread;
                c.radius = S.radius;
                c.sides = std::clamp(S.sides, 48, 96);
                c.thread.pitch = P.pitch / a;
                c.thread.depth = 0.5 * P.pitch / su;
                c.thread.flankAngle = deg(std::atan(std::tan(rad(15)) * su / a));
                c.thread.pitchLine = 0.5;
                c.thread.starts = P.starts;
                c.thread.leftHand = hand * mir < 0;
            } else {
                c.kind = ShaftPiece::Plain;
                c.radius = S.radius;
                c.sides = std::max(S.sides, 12);
            }
            pieces.push_back(c);
        };
        double z = 0;
        P.gear = GearParams();
        P.gear.teeth = 0;
        for (const Band& B : merged) {
            gap(z, B.z0);
            ShaftPiece c;
            c.z0 = pieces.empty() ? 0 : pieces.back().z1;
            c.z1 = B.z1;
            if (B.worm) {
                c.kind = ShaftPiece::Thread;
                c.radius = (P.radius + k * m) / su;
                c.sides = std::clamp(S.sides, 48, 96);
                c.thread.pitch = P.pitch / a;
                c.thread.depth = 2.25 * k * m / su;
                c.thread.flankAngle = deg(std::atan(std::tan(rad(o.pressureAngle)) * su / a));
                c.thread.pitchLine = 1.25 / 2.25;
                c.thread.starts = P.starts;
                c.thread.leftHand = hand * mir < 0;
            } else {
                c.kind = ShaftPiece::Gear;
                GearParams& G = c.gear;
                G.kind = GearKind::Spur;
                G.module = m / su;
                G.teeth = P.teeth;
                // A wheel's teeth: the worm's 20° along its axis is their end face's.
                G.pressureAngle = B.prio == 1 ? deg(std::atan(std::tan(rad(o.pressureAngle)) * std::cos(rad(B.helix))))
                                              : o.pressureAngle;
                G.helixAngle = mir * deg(std::atan(std::tan(rad(B.helix)) * a / su));
                G.backlash = o.backlash / su;
                G.toothDepth = k;
                G.faceWidth = S.length;
                G.bore = 2 * S.bore;
                G.flankSteps = o.flankSteps;
                G.boreSegments = std::clamp(S.sides, 16, 128);
                if (P.gear.teeth == 0) P.gear = G;
            }
            pieces.push_back(c);
            z = B.z1;
            GearUpBand out;
            out.z0 = B.z0;
            out.z1 = B.z1;
            out.worm = B.worm;
            out.helix = B.helix;
            out.with = B.with;
            P.bands.push_back(out);
        }
        gap(z, S.length);
        if (!pieces.empty()) pieces.back().z1 = S.length;
        for (int j = 0; j < n; ++j)
            if (plan.parts[j].group >= 0 && plan.parts[j].def == P.def) {
                plan.parts[j].pieces = pieces;
                plan.parts[j].bands = P.bands;
                plan.parts[j].gear = P.gear;
            }
    }

    // ---- what to tell ----------------------------------------------------------------------------------------
    std::vector<std::string> notes;
    for (const GearUpPart& P : plan.parts) {
        if (!P.round) notes.push_back(P.name + " " + P.why + ": left as it is.");
        else if (P.asked == GearRole::Leave) notes.push_back(P.name + ": left as it is, as asked.");
        else if (P.group < 0) notes.push_back(P.name + " touches none of the others: left as it is.");
    }
    for (const std::string& s : nearMiss) notes.push_back(s);
    for (const std::string& s : roleNotes) notes.push_back(s);
    // A long rod left to be a plain gear beside another: perhaps meant to drive something along it.
    std::set<Id> hinted;
    for (int i = 0; i < n; ++i) {
        const GearUpPart& P = plan.parts[i];
        if (P.asked != GearRole::Auto || P.role != GearRole::Gear || !hasParallel[i] || P.length < 4 * 2 * P.radius ||
            !hinted.insert(P.def).second)
            continue;
        notes.push_back(P.name + " is a long rod: to make it an actuator that moves a nut along it as it turns, set it to "
                        "Lead screw.");
    }
    std::set<Id> told;
    for (const GearUpPart& P : plan.parts) {
        if (P.group < 0) continue;
        plan.largestMove = std::max(plan.largestMove, P.move.length());
        if (P.move.length() > 1e-6)
            notes.push_back(P.name + " moves " + mm(P.move.length()) + " to mesh with " + plan.parts[P.driver].name + ".");
        if (!told.count(P.def)) {
            told.insert(P.def);
            int others = 0;
            for (Id j = 0; j < (Id)st.instances.size(); ++j)
                if (st.instances[j].alive && st.instances[j].def == P.def && !instances.count(j)) ++others;
            if (others)
                notes.push_back(P.name + " has " + std::to_string(others) + (others == 1 ? " other copy" : " other copies") +
                                " not selected: it gets the teeth too (Make Unique first to keep it plain).");
        }
    }
    for (const GearUpPair& pr : plan.pairs) {
        if (!pr.worm) continue;
        const GearUpPart &W = plan.parts[pr.a], &H = plan.parts[pr.b];
        char buf[96];
        std::snprintf(buf, sizeof buf, "%g", double(H.teeth) / W.starts);
        notes.push_back("The worm " + W.name + " turns " + H.name + " once every " + buf + " turns" +
                        (W.leadAngle < 5 ? ", and holds it: the wheel cannot turn the worm back." : "."));
    }
    std::set<Id> toldLead;
    for (const GearUpPart& P : plan.parts) {
        if (P.role != GearRole::LeadScrew || !toldLead.insert(P.def).second) continue;
        char buf[160];
        std::snprintf(buf, sizeof buf, " (Tr %g×%g%s): a nut on it travels %s per turn.", std::round(P.radius * 2e4) / 10,
                      std::round(P.lead * 1e4) / 10, P.starts > 1 ? (" P" + std::to_string((int)std::round(P.pitch * 1e4) / 10.0)).c_str() : "",
                      mm(P.lead).c_str());
        notes.push_back(P.name + " is a lead screw" + buf);
    }
    const double alpha = rad(o.pressureAngle);
    const int undercut = (int)std::floor(2 / (std::sin(alpha) * std::sin(alpha)) + 1e-9); // 17 at 20°
    int fewest = 1 << 30;
    std::string fewestName;
    for (int i = 0; i < n; ++i)
        if (toothed(i) && plan.parts[i].teeth < fewest) {
            fewest = plan.parts[i].teeth;
            fewestName = plan.parts[i].name;
        }
    if (fewest < undercut)
        notes.push_back(fewestName + " gets " + std::to_string(fewest) + " teeth: under " + std::to_string(undercut) +
                        " they are thin at the root. Smaller teeth (more of them) are stronger.");
    plan.notes.insert(plan.notes.begin(), notes.begin(), notes.end());
    return true;
}

bool applyGears(ModelState& st, const GearUpPlan& plan, std::string* err) {
    // Build every definition first: on failure nothing changes.
    std::map<Id, Mesh> built;
    for (const GearUpPart& P : plan.parts) {
        if (P.group < 0 || built.count(P.def)) continue;
        if (P.def < 0 || P.def >= (Id)st.defs.size()) return fail(err, "The model changed.");
        const Mesh& old = st.defs[P.def].mesh;
        Mesh g;
        g.groundFacesDown = old.groundFacesDown;
        std::string e;
        if (!buildShaft(P.pieces, P.shape.bore, std::clamp(P.shape.sides, 16, 128), g, &e)) return fail(err, P.name + ": " + e);
        // Gear coordinates (axis Z, tooth 0 along X) to the definition's.
        const RoundShape& s = P.shape;
        const Vec3 u = s.ref, v = s.axis.cross(s.ref), a = s.axis;
        Mat4 M;
        M.at(0, 0) = u.x; M.at(1, 0) = u.y; M.at(2, 0) = u.z;
        M.at(0, 1) = v.x; M.at(1, 1) = v.y; M.at(2, 1) = v.z;
        M.at(0, 2) = a.x; M.at(1, 2) = a.y; M.at(2, 2) = a.z;
        M.at(0, 3) = s.base.x; M.at(1, 3) = s.base.y; M.at(2, 3) = s.base.z;
        std::set<Id> all;
        for (Id i = 0; i < (Id)g.vertices.size(); ++i) all.insert(i);
        g.transformVertices(all, M, false);
        // It keeps its colours: what most of its faces were painted.
        std::map<Id, double> front, back;
        for (Id f = 0; f < (Id)old.faces.size(); ++f)
            if (old.faces[f].alive) {
                const double ar = old.faceArea(f);
                front[old.faces[f].front.material] += ar;
                back[old.faces[f].back.material] += ar;
            }
        auto most = [](const std::map<Id, double>& w) {
            Id best = kNone;
            double bw = -1;
            for (const auto& [id, x] : w)
                if (x > bw) {
                    bw = x;
                    best = id;
                }
            return best;
        };
        const Id fm = most(front), bm = most(back);
        for (Face& F : g.faces)
            if (F.alive) {
                F.front.material = fm;
                F.back.material = bm;
            }
        g.touch();
        built.emplace(P.def, std::move(g));
    }
    for (auto& [d, g] : built) st.defs[d].mesh = std::move(g);
    for (const GearUpPart& P : plan.parts) {
        if (P.group < 0) continue;
        Instance& in = st.instances[P.instance];
        const Mat4 turn = Mat4::translation(P.base) * Mat4::rotation(P.axis, P.turn) * Mat4::translation(P.base * -1.0);
        in.xf = Mat4::translation(P.move) * turn * in.xf;
    }
    return true;
}

} // namespace animus
