// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Triangulate.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace animus {

namespace {

struct Ctx {
    std::vector<Vec2> pts;
    double eps = 1e-18; // area epsilon, scaled to polygon size

    double cross(int a, int b, int c) const { return (pts[b] - pts[a]).cross(pts[c] - pts[a]); }
    bool same(int a, int b) const {
        Vec2 d = pts[a] - pts[b];
        return std::fabs(d.x) <= 1e-12 && std::fabs(d.y) <= 1e-12;
    }
    // Inclusive point-in-triangle test for CCW triangle (a,b,c).
    bool inTri(int a, int b, int c, int p) const {
        return cross(a, b, p) >= -eps && cross(b, c, p) >= -eps && cross(c, a, p) >= -eps;
    }
};

double loopArea(const Ctx& c, const std::vector<int>& loop) {
    return signedArea2D((int)loop.size(), [&](int i) { return c.pts[loop[i]]; });
}

// Merge a hole (CW) into the outer polygon (CCW) through a mutually visible bridge
// (Eberly's "Triangulation by ear clipping", section 3).
// Segments p-q and a-b share a point other than an endpoint they have in
// common (by position).
bool segmentsTouch(const Ctx& c, int p, int q, int a, int b) {
    const Vec2 P = c.pts[p], Q = c.pts[q], A = c.pts[a], B = c.pts[b];
    auto same = [](const Vec2& x, const Vec2& y) { return std::fabs(x.x - y.x) <= 1e-12 && std::fabs(x.y - y.y) <= 1e-12; };
    const bool shareP = same(P, A) || same(P, B), shareQ = same(Q, A) || same(Q, B);
    auto orient = [](const Vec2& o, const Vec2& u, const Vec2& v) { return (u - o).cross(v - o); };
    const double e = c.eps;
    const double d1 = orient(A, B, P), d2 = orient(A, B, Q), d3 = orient(P, Q, A), d4 = orient(P, Q, B);
    if (((d1 > e && d2 < -e) || (d1 < -e && d2 > e)) && ((d3 > e && d4 < -e) || (d3 < -e && d4 > e))) return true;
    // A point of one lying on the other (not a shared endpoint).
    auto on = [&](const Vec2& x, const Vec2& s0, const Vec2& s1, double d) {
        if (std::fabs(d) > e) return false;
        return x.x >= std::min(s0.x, s1.x) - 1e-12 && x.x <= std::max(s0.x, s1.x) + 1e-12 && x.y >= std::min(s0.y, s1.y) - 1e-12 &&
               x.y <= std::max(s0.y, s1.y) + 1e-12;
    };
    if (!shareP && on(P, A, B, d1)) return true;
    if (!shareQ && on(Q, A, B, d2)) return true;
    if (!same(A, P) && !same(A, Q) && on(A, P, Q, d3)) return true;
    if (!same(B, P) && !same(B, Q) && on(B, P, Q, d4)) return true;
    return false;
}

// The bridge from polygon vertex poly[i] to point m runs inside the polygon
// at that vertex (O'Rourke's InCone) and crosses or touches nothing.
bool bridgeOk(const Ctx& c, const std::vector<int>& poly, int i, int m, const std::vector<int>& hole,
              const std::vector<std::vector<int>>& holes, size_t firstOther) {
    const int n = (int)poly.size();
    const int a = poly[i], a0 = poly[(i + n - 1) % n], a1 = poly[(i + 1) % n];
    auto orient = [&](int o, int u, int v) { return c.cross(o, u, v); };
    const bool inCone = orient(a0, a, a1) >= 0 ? orient(a, m, a0) > c.eps && orient(m, a, a1) > c.eps
                                               : !(orient(a, m, a1) >= -c.eps && orient(m, a, a0) >= -c.eps);
    if (!inCone) return false;
    for (int k = 0; k < n; ++k)
        if (segmentsTouch(c, a, m, poly[k], poly[(k + 1) % n])) return false;
    const int h = (int)hole.size();
    for (int k = 0; k < h; ++k)
        if (segmentsTouch(c, a, m, hole[k], hole[(k + 1) % h])) return false;
    for (size_t j = firstOther; j < holes.size(); ++j)
        for (int k = 0, sz = (int)holes[j].size(); k < sz; ++k)
            if (segmentsTouch(c, a, m, holes[j][k], holes[j][(k + 1) % sz])) return false;
    return true;
}

void bridgeHole(const Ctx& c, std::vector<int>& poly, const std::vector<int>& hole, const std::vector<std::vector<int>>& holes,
                size_t firstOther) {
    int mi = 0;
    for (int i = 1; i < (int)hole.size(); ++i)
        if (c.pts[hole[i]].x > c.pts[hole[mi]].x) mi = i;
    Vec2 M = c.pts[hole[mi]];

    // Cast a ray towards +x, find the nearest polygon edge hit.
    double bestX = std::numeric_limits<double>::infinity();
    int bestPos = -1;
    for (int i = 0; i < (int)poly.size(); ++i) {
        Vec2 a = c.pts[poly[i]], b = c.pts[poly[(i + 1) % poly.size()]];
        if ((a.y > M.y) == (b.y > M.y) && a.y != M.y && b.y != M.y) continue;
        if (a.y == b.y) {
            if (a.y != M.y) continue;
            double x = std::min(a.x, b.x);
            if (x >= M.x && x < bestX) { bestX = x; bestPos = a.x < b.x ? i : (int)((i + 1) % poly.size()); }
            continue;
        }
        double x = a.x + (M.y - a.y) * (b.x - a.x) / (b.y - a.y);
        if (x < M.x - 1e-15 || x >= bestX) continue;
        bestX = x;
        // Candidate: the endpoint with the larger x.
        bestPos = a.x > b.x ? i : (int)((i + 1) % poly.size());
        if (x == a.x && M.y == a.y) bestPos = i;
        if (x == b.x && M.y == b.y) bestPos = (int)((i + 1) % poly.size());
    }
    if (bestPos < 0) {
        // Should not happen for valid input; fall back to the closest vertex.
        double bd = std::numeric_limits<double>::infinity();
        for (int i = 0; i < (int)poly.size(); ++i) {
            double d = (c.pts[poly[i]] - M).length();
            if (d < bd) { bd = d; bestPos = i; }
        }
    }

    Vec2 I(bestX, M.y);
    Vec2 P = c.pts[poly[bestPos]];
    // If any reflex vertex lies inside triangle (M, I, P), pick the one with the
    // smallest angle to the ray instead.
    if (std::isfinite(bestX)) {
        auto inside = [&](const Vec2& q) {
            Vec2 a = M, b = I, d = P;
            double s = (b - a).cross(d - a);
            if (std::fabs(s) < 1e-300) return false;
            double c1 = (b - a).cross(q - a), c2 = (d - b).cross(q - b), c3 = (a - d).cross(q - d);
            if (s > 0) return c1 >= 0 && c2 >= 0 && c3 >= 0;
            return c1 <= 0 && c2 <= 0 && c3 <= 0;
        };
        double bestAng = std::numeric_limits<double>::infinity();
        double bestDist = std::numeric_limits<double>::infinity();
        int n = (int)poly.size();
        for (int i = 0; i < n; ++i) {
            if (i == bestPos) continue;
            int pi = poly[(i + n - 1) % n], ci = poly[i], ni = poly[(i + 1) % n];
            if (c.cross(pi, ci, ni) > 0) continue; // convex -> not reflex
            Vec2 q = c.pts[ci];
            if (q.x < M.x) continue;
            if (!inside(q)) continue;
            Vec2 d = q - M;
            double ang = std::atan2(std::fabs(d.y), d.x);
            double dist = d.length();
            if (ang < bestAng - 1e-12 || (std::fabs(ang - bestAng) <= 1e-12 && dist < bestDist)) {
                bestAng = ang;
                bestDist = dist;
                bestPos = i;
            }
        }
    }

    // Lined-up holes (corners at the same height) can leave the ray running
    // along an earlier bridge or edge; then the nearest vertex the hole can
    // see is taken instead.
    if (!bridgeOk(c, poly, bestPos, hole[mi], hole, holes, firstOther)) {
        std::vector<std::pair<double, int>> order;
        for (int i = 0; i < (int)poly.size(); ++i) order.push_back({(c.pts[poly[i]] - M).length(), i});
        std::sort(order.begin(), order.end());
        bool found = false;
        for (int hm = 0; hm < (int)hole.size() && !found; ++hm) {
            const int start = hm == 0 ? mi : (mi + hm) % (int)hole.size();
            for (const auto& [d, i] : order)
                if (bridgeOk(c, poly, i, hole[start], hole, holes, firstOther)) {
                    bestPos = i;
                    mi = start;
                    found = true;
                    break;
                }
        }
    }

    std::vector<int> out;
    out.reserve(poly.size() + hole.size() + 2);
    for (int i = 0; i <= bestPos; ++i) out.push_back(poly[i]);
    for (int k = 0; k <= (int)hole.size(); ++k) out.push_back(hole[(mi + k) % hole.size()]);
    out.push_back(poly[bestPos]);
    for (int i = bestPos + 1; i < (int)poly.size(); ++i) out.push_back(poly[i]);
    poly.swap(out);
}

} // namespace

std::vector<std::array<int, 3>> triangulatePolygon(const std::vector<std::vector<Vec2>>& loops) {
    std::vector<std::array<int, 3>> tris;
    if (loops.empty() || loops[0].size() < 3) return tris;

    Ctx c;
    std::vector<std::vector<int>> idx;
    double minX = 1e300, minY = 1e300, maxX = -1e300, maxY = -1e300;
    for (const auto& l : loops) {
        std::vector<int> li;
        for (const Vec2& p : l) {
            li.push_back((int)c.pts.size());
            c.pts.push_back(p);
            minX = std::min(minX, p.x); maxX = std::max(maxX, p.x);
            minY = std::min(minY, p.y); maxY = std::max(maxY, p.y);
        }
        idx.push_back(std::move(li));
    }
    double scale = std::max(maxX - minX, maxY - minY);
    c.eps = scale * scale * 1e-13;

    std::vector<int> poly = idx[0];
    if (loopArea(c, poly) < 0) std::reverse(poly.begin(), poly.end());

    std::vector<std::vector<int>> holes;
    for (size_t i = 1; i < idx.size(); ++i) {
        if (idx[i].size() < 3) continue;
        std::vector<int> h = idx[i];
        if (loopArea(c, h) > 0) std::reverse(h.begin(), h.end());
        holes.push_back(std::move(h));
    }
    std::sort(holes.begin(), holes.end(), [&](const std::vector<int>& a, const std::vector<int>& b) {
        double ax = -1e300, bx = -1e300;
        for (int i : a) ax = std::max(ax, c.pts[i].x);
        for (int i : b) bx = std::max(bx, c.pts[i].x);
        return ax > bx;
    });
    for (size_t i = 0; i < holes.size(); ++i) bridgeHole(c, poly, holes[i], holes, i + 1);

    // Ear clipping.
    std::vector<int> v = poly;
    int guard = 0;
    while (v.size() > 3 && guard < 100000) {
        ++guard;
        int n = (int)v.size();
        bool clipped = false;
        for (int i = 0; i < n; ++i) {
            int a = v[(i + n - 1) % n], b = v[i], d = v[(i + 1) % n];
            double cr = c.cross(a, b, d);
            if (cr <= c.eps) continue;
            bool ear = true;
            for (int k = 0; k < n; ++k) {
                int p = v[k];
                if (p == a || p == b || p == d) continue;
                if (c.same(p, a) || c.same(p, b) || c.same(p, d)) continue;
                // Only reflex vertices can be inside an ear.
                int pp = v[(k + n - 1) % n], pn = v[(k + 1) % n];
                if (c.cross(pp, p, pn) > c.eps) continue;
                if (c.inTri(a, b, d, p)) { ear = false; break; }
            }
            if (!ear) continue;
            tris.push_back({a, b, d});
            v.erase(v.begin() + i);
            clipped = true;
            break;
        }
        if (clipped) continue;
        // Remove degenerate (collinear / spike) vertices.
        bool removed = false;
        for (int i = 0; i < n; ++i) {
            int a = v[(i + n - 1) % n], b = v[i], d = v[(i + 1) % n];
            if (std::fabs(c.cross(a, b, d)) <= c.eps || c.same(a, b) || c.same(b, d)) {
                v.erase(v.begin() + i);
                removed = true;
                break;
            }
        }
        if (removed) continue;
        // Last resort for self-intersecting input: clip the most convex vertex.
        int best = -1;
        double bc = -1e300;
        for (int i = 0; i < n; ++i) {
            double cr = c.cross(v[(i + n - 1) % n], v[i], v[(i + 1) % n]);
            if (cr > bc) { bc = cr; best = i; }
        }
        if (bc > 0) tris.push_back({v[(best + n - 1) % n], v[best], v[(best + 1) % n]});
        v.erase(v.begin() + best);
    }
    if (v.size() == 3 && c.cross(v[0], v[1], v[2]) > c.eps) tris.push_back({v[0], v[1], v[2]});
    return tris;
}

void flipDegenerateTriangles(const std::vector<Vec2>& flat, std::vector<std::array<int, 3>>& tris) {
    double scale = 0;
    for (const Vec2& p : flat) scale = std::max({scale, std::fabs(p.x), std::fabs(p.y)});
    const double eps = 1e-12 * std::max(scale * scale, 1e-12);
    auto area = [&](const std::array<int, 3>& t) {
        return (flat[t[1]] - flat[t[0]]).cross(flat[t[2]] - flat[t[0]]);
    };
    for (int round = 0; round < (int)tris.size() * 3; ++round) {
        bool changed = false;
        for (size_t a = 0; a < tris.size() && !changed; ++a) {
            if (std::fabs(area(tris[a])) > eps) continue;
            // Longest side i->j of the degenerate triangle (i, j, k).
            int best = 0;
            double bl = -1;
            for (int s = 0; s < 3; ++s) {
                double l = (flat[tris[a][(s + 1) % 3]] - flat[tris[a][s]]).length();
                if (l > bl) { bl = l; best = s; }
            }
            int i = tris[a][best], j = tris[a][(best + 1) % 3], k = tris[a][(best + 2) % 3];
            for (size_t b = 0; b < tris.size(); ++b) {
                if (b == a) continue;
                for (int s = 0; s < 3; ++s) {
                    if (tris[b][s] != j || tris[b][(s + 1) % 3] != i) continue;
                    int l = tris[b][(s + 2) % 3];
                    std::array<int, 3> t1{k, i, l}, t2{l, j, k};
                    if (area(t1) <= eps || area(t2) <= eps) continue;
                    tris[a] = t1;
                    tris[b] = t2;
                    changed = true;
                    break;
                }
                if (changed) break;
            }
        }
        if (!changed) break;
    }
}

} // namespace animus
