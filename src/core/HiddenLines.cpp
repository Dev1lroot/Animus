// SPDX-License-Identifier: AGPL-3.0-or-later
#include "HiddenLines.h"

#include "Components.h"
#include "Triangulate.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace animus {

std::vector<ProjectionPart> projectionParts(const Document& doc, bool wholeModel) {
    const ModelState& st = doc.state;
    const Selection& sel = doc.selection;
    const std::vector<PlacedInstance> placed = placedInstances(st);
    std::vector<ProjectionPart> parts;
    const bool selected = !wholeModel && (!sel.faces.empty() || !sel.edges.empty() || !sel.instances.empty());
    if (!selected) {
        ProjectionPart loose;
        loose.mesh = &st.mesh;
        parts.push_back(loose);
        for (const PlacedInstance& p : placed) {
            ProjectionPart part;
            part.mesh = &st.defs[p.def].mesh;
            part.xf = p.xf;
            parts.push_back(part);
        }
        return parts;
    }
    // Selected components, with everything inside them.
    for (const PlacedInstance& p : placed)
        if (p.root != kNone && sel.instances.count(p.root)) {
            ProjectionPart part;
            part.mesh = &st.defs[p.def].mesh;
            part.xf = p.xf;
            parts.push_back(part);
        }
    // Selected faces and edges of the mesh being edited (placed where its component is).
    if (!sel.faces.empty() || !sel.edges.empty()) {
        ProjectionPart part;
        part.mesh = &doc.mesh();
        part.all = false;
        part.faces.assign(sel.faces.begin(), sel.faces.end());
        part.edges.assign(sel.edges.begin(), sel.edges.end());
        if (st.editing != kNone)
            for (const PlacedInstance& p : placed)
                if (p.inst == st.editing) part.xf = p.xf;
        parts.push_back(part);
    }
    return parts;
}

void projectionAxes(const Vec3& dirIn, const Vec3& upHint, Vec3& right, Vec3& up) {
    const Vec3 dir = dirIn.normalized();
    Vec3 u = upHint.length() > 1e-12 ? upHint.normalized() : Vec3(0, 0, 1);
    if (std::fabs(dir.dot(u)) > 0.999) u = std::fabs(dir.dot(Vec3(0, 1, 0))) > 0.999 ? Vec3(0, 0, 1) : Vec3(0, 1, 0);
    right = dir.cross(u).normalized();
    up = right.cross(dir).normalized();
}

bool namedView(const std::string& nameIn, Vec3& dir, Vec3& up) {
    std::string name = nameIn;
    for (char& c : name) c = (char)std::tolower((unsigned char)c);
    up = Vec3(0, 0, 1);
    if (name == "front") dir = Vec3(0, 1, 0);
    else if (name == "back") dir = Vec3(0, -1, 0);
    else if (name == "left") dir = Vec3(1, 0, 0);
    else if (name == "right") dir = Vec3(-1, 0, 0);
    else if (name == "top") dir = Vec3(0, 0, -1), up = Vec3(0, 1, 0);
    else if (name == "bottom") dir = Vec3(0, 0, 1), up = Vec3(0, -1, 0);
    else if (name == "iso") dir = Vec3(1, 1, -0.8).normalized();
    else return false;
    return true;
}

namespace {

struct Tri {
    Vec2 p[3];
    double ax = 0, ay = 0, ac = 0; // depth on the picture: ax*x + ay*y + ac
    Vec3 n;                        // world plane: n . x = c
    double c = 0;
    Vec2 mn, mx;
};

struct EdgeIn {
    Vec3 a, b; // world
};

} // namespace

Projection projectHiddenLines(const Document& doc, const std::vector<ProjectionPart>& parts, const ProjectionOptions& opt) {
    Projection out;
    const Vec3 dir = opt.dir.normalized();
    Vec3 right, up;
    projectionAxes(dir, opt.up, right, up);
    auto to2 = [&](const Vec3& p) { return Vec2(p.dot(right), p.dot(up)); };

    // Faces as triangles (they hide what is behind them, from either side) and edges to draw.
    std::vector<Tri> tris;
    std::vector<EdgeIn> edges;
    struct FaceFill {
        std::vector<std::vector<Vec2>> loops;
        Color color;
        double depth;
    };
    std::vector<FaceFill> fills;
    Vec3 mn(1e300, 1e300, 1e300), mx(-1e300, -1e300, -1e300);
    const Vec3 light = (right * -0.35 + up * 0.75 - dir * 0.55).normalized();
    for (const ProjectionPart& part : parts) {
        const Mesh& m = *part.mesh;
        std::vector<Id> faces, edgeIds;
        if (part.all) {
            for (Id f = 0; f < (Id)m.faces.size(); ++f)
                if (m.faces[f].alive && !m.faces[f].hidden) faces.push_back(f);
            for (Id e = 0; e < (Id)m.edges.size(); ++e)
                if (m.edges[e].alive) edgeIds.push_back(e);
        } else {
            std::unordered_set<Id> es;
            for (Id f : part.faces)
                if (f >= 0 && f < (Id)m.faces.size() && m.faces[f].alive && !m.faces[f].hidden) {
                    faces.push_back(f);
                    for (Id e : m.faceEdges(f)) es.insert(e);
                }
            for (Id e : part.edges)
                if (e >= 0 && e < (Id)m.edges.size() && m.edges[e].alive) es.insert(e);
            edgeIds.assign(es.begin(), es.end());
            std::sort(edgeIds.begin(), edgeIds.end());
        }
        std::unordered_set<Id> partFaces(faces.begin(), faces.end());
        auto worldNormal = [&](Id f) { return transformCovector(part.xf, m.faces[f].normal).normalized(); };
        for (Id f : faces) {
            const Face& F = m.faces[f];
            if (F.outer.size() < 3) continue;
            const Vec3 n = worldNormal(f);
            if (n.length2() < 0.5) continue;
            // The loops in the face's own plane, then triangulated.
            Vec3 u = std::fabs(n.x) < 0.9 ? Vec3(1, 0, 0).cross(n).normalized() : Vec3(0, 1, 0).cross(n).normalized();
            const Vec3 v = n.cross(u);
            std::vector<std::vector<Vec2>> flat;
            std::vector<Vec3> world;
            std::vector<std::vector<Vec2>> pic;
            auto addLoop = [&](const std::vector<Id>& L) {
                flat.emplace_back();
                pic.emplace_back();
                for (Id id : L) {
                    const Vec3 w = part.xf.transformPoint(m.pos(id));
                    world.push_back(w);
                    flat.back().push_back(Vec2(w.dot(u), w.dot(v)));
                    pic.back().push_back(to2(w));
                    mn = Vec3(std::min(mn.x, w.x), std::min(mn.y, w.y), std::min(mn.z, w.z));
                    mx = Vec3(std::max(mx.x, w.x), std::max(mx.y, w.y), std::max(mx.z, w.z));
                }
            };
            addLoop(F.outer);
            for (const auto& h : F.holes) addLoop(h);
            const double c = n.dot(world[0]);
            for (const auto& t : triangulatePolygon(flat)) {
                Tri tr;
                double d[3];
                for (int k = 0; k < 3; ++k) {
                    tr.p[k] = to2(world[t[k]]);
                    d[k] = world[t[k]].dot(dir);
                }
                // depth = ax*x + ay*y + ac through the three corners.
                const Vec2 e1 = tr.p[1] - tr.p[0], e2 = tr.p[2] - tr.p[0];
                const double det = e1.x * e2.y - e1.y * e2.x;
                if (std::fabs(det) < 1e-18) continue; // seen edge on: it covers nothing
                const double d1 = d[1] - d[0], d2 = d[2] - d[0];
                tr.ax = (d1 * e2.y - d2 * e1.y) / det;
                tr.ay = (e1.x * d2 - e2.x * d1) / det;
                tr.ac = d[0] - tr.ax * tr.p[0].x - tr.ay * tr.p[0].y;
                tr.n = n;
                tr.c = c;
                tr.mn = Vec2(std::min({tr.p[0].x, tr.p[1].x, tr.p[2].x}), std::min({tr.p[0].y, tr.p[1].y, tr.p[2].y}));
                tr.mx = Vec2(std::max({tr.p[0].x, tr.p[1].x, tr.p[2].x}), std::max({tr.p[0].y, tr.p[1].y, tr.p[2].y}));
                tris.push_back(tr);
            }
            if (opt.faces && std::fabs(n.dot(dir)) > 1e-9) {
                // The side seen: its material's colour (or the style's front/back colour), lit by its normal.
                const bool front = n.dot(dir) < 0;
                const Id mat = front ? F.front.material : F.back.material;
                Color col = front ? doc.style.frontColor : doc.style.backColor;
                if (const Material* mm = doc.material(mat)) col = mm->color;
                const Vec3 seen = front ? n : -n;
                const double k = 0.74 + 0.30 * std::max(0.0, seen.dot(light));
                FaceFill ff;
                ff.loops = pic;
                ff.color = Color(std::min(1.0f, (float)(col.r * k)), std::min(1.0f, (float)(col.g * k)), std::min(1.0f, (float)(col.b * k)), 1.0f);
                double sum = 0;
                for (const Vec3& w : world) sum += w.dot(dir);
                ff.depth = sum / world.size();
                fills.push_back(std::move(ff));
            }
        }
        for (Id e : edgeIds) {
            const Edge& E = m.edges[e];
            if (E.hidden) continue;
            if (E.soft) {
                // A smooth edge shows only where the surface turns away: a silhouette.
                int toward = 0, away = 0;
                for (Id f : m.edgeFaces(e)) {
                    if (!partFaces.count(f)) continue;
                    (worldNormal(f).dot(dir) < 0 ? toward : away)++;
                }
                if (!(toward && away)) continue;
            }
            EdgeIn in{part.xf.transformPoint(m.pos(E.v[0])), part.xf.transformPoint(m.pos(E.v[1]))};
            for (const Vec3& w : {in.a, in.b}) {
                mn = Vec3(std::min(mn.x, w.x), std::min(mn.y, w.y), std::min(mn.z, w.z));
                mx = Vec3(std::max(mx.x, w.x), std::max(mx.y, w.y), std::max(mx.z, w.z));
            }
            edges.push_back(in);
        }
    }
    if (edges.empty() && fills.empty()) return out;
    // Nearest first: of edges that fall on the same line in the picture, the nearest is the one drawn.
    std::stable_sort(edges.begin(), edges.end(), [&](const EdgeIn& x, const EdgeIn& y) {
        return x.a.dot(dir) + x.b.dot(dir) < y.a.dot(dir) + y.b.dot(dir);
    });
    const double size = std::max((mx - mn).length(), 1e-6);
    const double eps = std::max(kTol, size * 1e-7);       // on a plane, in depth
    const double eps2 = std::max(kTol * 0.1, size * 1e-7); // in the picture

    // Triangles by cells of the picture, so an edge meets only those near it.
    Vec2 gmn(1e300, 1e300), gmx(-1e300, -1e300);
    for (const Tri& t : tris) {
        gmn = Vec2(std::min(gmn.x, t.mn.x), std::min(gmn.y, t.mn.y));
        gmx = Vec2(std::max(gmx.x, t.mx.x), std::max(gmx.y, t.mx.y));
    }
    const int cells = tris.empty() ? 1 : std::clamp((int)std::sqrt((double)tris.size()) * 2, 1, 512);
    const double cw = std::max((gmx.x - gmn.x) / cells, 1e-12), ch = std::max((gmx.y - gmn.y) / cells, 1e-12);
    std::vector<std::vector<int>> grid((size_t)cells * cells);
    auto cellX = [&](double x) { return std::clamp((int)std::floor((x - gmn.x) / cw), 0, cells - 1); };
    auto cellY = [&](double y) { return std::clamp((int)std::floor((y - gmn.y) / ch), 0, cells - 1); };
    for (int i = 0; i < (int)tris.size(); ++i)
        for (int y = cellY(tris[i].mn.y); y <= cellY(tris[i].mx.y); ++y)
            for (int x = cellX(tris[i].mn.x); x <= cellX(tris[i].mx.x); ++x) grid[(size_t)y * cells + x].push_back(i);
    std::vector<int> stamp(tris.size(), -1);

    // The same line twice (two components touching, a face and its edge) is drawn once.
    struct Key {
        long long v[4];
        bool operator==(const Key& o) const { return std::equal(v, v + 4, o.v); }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            size_t h = 1469598103934665603ull;
            for (long long x : k.v) h = (h ^ (size_t)x) * 1099511628211ull;
            return h;
        }
    };
    std::unordered_set<Key, KeyHash> drawn;
    const double q = eps2 * 10;

    for (int ei = 0; ei < (int)edges.size(); ++ei) {
        const EdgeIn& E = edges[ei];
        const Vec2 a = to2(E.a), b = to2(E.b);
        const Vec2 ab = b - a;
        const double len = std::sqrt(ab.x * ab.x + ab.y * ab.y);
        if (len < eps2) continue; // seen end on: a point
        {
            long long k1[2] = {std::llround(a.x / q), std::llround(a.y / q)}, k2[2] = {std::llround(b.x / q), std::llround(b.y / q)};
            if (std::make_pair(k2[0], k2[1]) < std::make_pair(k1[0], k1[1])) std::swap(k1, k2);
            if (!drawn.insert(Key{{k1[0], k1[1], k2[0], k2[1]}}).second) continue;
        }
        const double da = E.a.dot(dir), db = E.b.dot(dir);
        std::vector<std::pair<double, double>> hidden;
        const Vec2 smn(std::min(a.x, b.x), std::min(a.y, b.y)), smx(std::max(a.x, b.x), std::max(a.y, b.y));
        auto test = [&](int ti) {
            const Tri& t = tris[ti];
            if (t.mx.x < smn.x || t.mn.x > smx.x || t.mx.y < smn.y || t.mn.y > smx.y) return;
            // An edge lying in the triangle's plane is on that face (or meets it there): not behind it.
            if (std::fabs(t.n.dot(E.a) - t.c) < eps && std::fabs(t.n.dot(E.b) - t.c) < eps) return;
            // Where the segment is inside the triangle (a little inside: an edge along its border is not covered).
            double t0 = 0, t1 = 1;
            const double area = (t.p[1].x - t.p[0].x) * (t.p[2].y - t.p[0].y) - (t.p[1].y - t.p[0].y) * (t.p[2].x - t.p[0].x);
            const double s = area > 0 ? 1 : -1;
            for (int k = 0; k < 3; ++k) {
                const Vec2 v0 = t.p[k], v1 = t.p[(k + 1) % 3];
                const Vec2 e = v1 - v0;
                const double el = std::sqrt(e.x * e.x + e.y * e.y);
                // A little outside every side: the face's triangles overlap at its diagonals, and an edge behind that
                // falls exactly on a border seen in front (where a visible edge is drawn) counts as hidden. An edge
                // on the face itself was left out above; one touching it is not deeper than it.
                const double g0 = s * (e.x * (a.y - v0.y) - e.y * (a.x - v0.x)) + eps2 * el;
                const double gd = s * (e.x * ab.y - e.y * ab.x);
                if (std::fabs(gd) < 1e-300) {
                    if (g0 < 0) return;
                    continue;
                }
                const double tc = -g0 / gd;
                if (gd > 0) t0 = std::max(t0, tc);
                else t1 = std::min(t1, tc);
                if (t0 >= t1) return;
            }
            // Behind the triangle where the edge is deeper than the face there.
            auto f = [&](double tt) {
                const Vec2 p = a + ab * tt;
                return (da + (db - da) * tt) - (t.ax * p.x + t.ay * p.y + t.ac);
            };
            const double f0 = f(t0), f1 = f(t1);
            const bool h0 = f0 > eps, h1 = f1 > eps;
            if (!h0 && !h1) return;
            if (h0 && h1) {
                hidden.push_back({t0, t1});
                return;
            }
            const double tx = t0 + (t1 - t0) * (eps - f0) / (f1 - f0);
            hidden.push_back(h0 ? std::make_pair(t0, tx) : std::make_pair(tx, t1));
        };
        if (!tris.empty())
            for (int y = cellY(smn.y); y <= cellY(smx.y); ++y)
                for (int x = cellX(smn.x); x <= cellX(smx.x); ++x)
                    for (int ti : grid[(size_t)y * cells + x])
                        if (stamp[ti] != ei) {
                            stamp[ti] = ei;
                            test(ti);
                        }
        std::sort(hidden.begin(), hidden.end());
        // Gaps between hidden pieces as narrow as the tolerance are closed; pieces no longer than it are left out.
        const double minT = 50 * eps2 / len;
        std::vector<std::pair<double, double>> merged;
        for (const auto& h : hidden) {
            if (!merged.empty() && h.first <= merged.back().second + minT) merged.back().second = std::max(merged.back().second, h.second);
            else merged.push_back(h);
        }
        // Hidden up to (or from) as near an end as that: hidden to the end.
        if (!merged.empty() && merged.front().first <= minT) merged.front().first = 0;
        if (!merged.empty() && merged.back().second >= 1 - minT) merged.back().second = 1;
        auto emit = [&](double s0, double s1, bool isHidden) {
            if (s1 - s0 <= minT) return;
            if (isHidden && !opt.hidden) return;
            out.segments.push_back({a + ab * s0, a + ab * s1, isHidden});
        };
        double at = 0;
        for (const auto& h : merged) {
            emit(at, h.first, false);
            emit(h.first, h.second, true);
            at = h.second;
        }
        emit(at, 1, false);
    }

    std::stable_sort(fills.begin(), fills.end(), [](const FaceFill& x, const FaceFill& y) { return x.depth > y.depth; });
    for (FaceFill& f : fills) out.faces.push_back({std::move(f.loops), f.color});

    out.mn = Vec2(1e300, 1e300);
    out.mx = Vec2(-1e300, -1e300);
    auto grow = [&](const Vec2& p) {
        out.mn = Vec2(std::min(out.mn.x, p.x), std::min(out.mn.y, p.y));
        out.mx = Vec2(std::max(out.mx.x, p.x), std::max(out.mx.y, p.y));
    };
    for (const auto& s : out.segments) grow(s.a), grow(s.b);
    for (const auto& f : out.faces)
        for (const auto& L : f.loops)
            for (const Vec2& p : L) grow(p);
    if (out.mn.x > out.mx.x) out.mn = out.mx = Vec2();
    return out;
}

} // namespace animus
