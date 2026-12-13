// SPDX-License-Identifier: AGPL-3.0-or-later
#include "SurfaceGen.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_set>

namespace animus {

namespace {

uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

uint64_t ekey(int a, int b) {
    if (a > b) std::swap(a, b);
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}

double smooth01(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3 - 2 * t);
}

double noise3(uint32_t seed, double x, double y, double z) {
    const double fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
    const int64_t ix = (int64_t)fx, iy = (int64_t)fy, iz = (int64_t)fz;
    const double tx = smooth01(x - fx), ty = smooth01(y - fy), tz = smooth01(z - fz);
    auto h = [&](int dx, int dy, int dz) { return surfaceHash(seed ^ uint32_t((iz + dz) * 0x632BE5AB), ix + dx, iy + dy, iz + dz); };
    auto lerp1 = [](double a, double b, double t) { return a + (b - a) * t; };
    const double a = lerp1(lerp1(h(0, 0, 0), h(1, 0, 0), tx), lerp1(h(0, 1, 0), h(1, 1, 0), tx), ty);
    const double b = lerp1(lerp1(h(0, 0, 1), h(1, 0, 1), tx), lerp1(h(0, 1, 1), h(1, 1, 1), tx), ty);
    return lerp1(a, b, tz);
}

// The unit sphere a rock is made from: an icosahedron cut once (42 corners, 80 triangles, wound outwards).
struct Ico {
    std::vector<Vec3> v;
    std::vector<std::array<int, 3>> f;
};
const Ico& icoSphere() {
    static const Ico ico = [] {
        Ico s;
        const double t = (1 + std::sqrt(5.0)) / 2;
        const double p[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                                 {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
        for (const auto& q : p) s.v.push_back(Vec3(q[0], q[1], q[2]).normalized());
        const int f[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                              {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                              {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
        std::unordered_map<uint64_t, int> mid;
        auto midpoint = [&](int a, int b) {
            const uint64_t k = ekey(a, b);
            auto it = mid.find(k);
            if (it != mid.end()) return it->second;
            s.v.push_back((s.v[a] + s.v[b]).normalized());
            return mid[k] = (int)s.v.size() - 1;
        };
        for (const auto& q : f) {
            const int a = midpoint(q[0], q[1]), b = midpoint(q[1], q[2]), c = midpoint(q[2], q[0]);
            s.f.push_back({q[0], a, c});
            s.f.push_back({q[1], b, a});
            s.f.push_back({q[2], c, b});
            s.f.push_back({a, b, c});
        }
        return s;
    }();
    return ico;
}

using PaintList = std::vector<std::pair<int, float>>;

PaintList halfway(const PaintList& a, const PaintList& b) {
    PaintList r;
    for (const auto& [m, w] : a) r.push_back({m, w * 0.5f});
    for (const auto& [m, w] : b) {
        auto it = std::find_if(r.begin(), r.end(), [&](const auto& e) { return e.first == m; });
        if (it != r.end()) it->second += w * 0.5f;
        else r.push_back({m, w * 0.5f});
    }
    return r;
}


// the size painted with m (1 when none was)
float scaleOf(const PaintList& p, int m) {
    for (const auto& e : p)
        if (e.first == m) return e.second;
    return 1;
}

PaintList halfwayScale(const PaintList& a, const PaintList& b) {
    PaintList r;
    for (const auto& [m, s] : a) r.push_back({m, (s + scaleOf(b, m)) * 0.5f});
    for (const auto& [m, s] : b)
        if (std::find_if(r.begin(), r.end(), [&](const auto& e) { return e.first == m; }) == r.end()) r.push_back({m, (1 + s) * 0.5f});
    return r;
}

float weightOf(const PaintList& p, int m) {
    for (const auto& e : p)
        if (e.first == m) return e.second;
    return 0;
}

// The icosahedron itself (12 corners, 20 triangles): pebbles, small enough that more would not show.
const Ico& icosahedron() {
    static const Ico ico = [] {
        Ico s;
        const Ico& fine = icoSphere();
        s.v.assign(fine.v.begin(), fine.v.begin() + 12);
        const int f[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                              {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                              {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
        for (const auto& q : f) s.f.push_back({q[0], q[1], q[2]});
        return s;
    }();
    return ico;
}

} // namespace

float HeightImage::at(double u, double vv) const {
    if (!valid()) return 0.5f;
    const double x = u * w - 0.5, y = vv * h - 0.5;
    const double fx = std::floor(x), fy = std::floor(y);
    const double tx = x - fx, ty = y - fy;
    auto wrap = [](int64_t i, int n) { const int64_t r = i % n; return int(r < 0 ? r + n : r); };
    const int x0 = wrap((int64_t)fx, w), x1 = wrap((int64_t)fx + 1, w), y0 = wrap((int64_t)fy, h), y1 = wrap((int64_t)fy + 1, h);
    const float a = v[size_t(y0) * w + x0], b = v[size_t(y0) * w + x1], c = v[size_t(y1) * w + x0], d = v[size_t(y1) * w + x1];
    return float((a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty);
}

double surfaceHash(uint32_t seed, int64_t a, int64_t b, int64_t c) {
    uint32_t h = mix32(seed ^ 0x9E3779B9U);
    h = mix32(h + uint32_t(a) * 0x85EBCA6BU + uint32_t(uint64_t(a) >> 32));
    h = mix32(h + uint32_t(b) * 0xC2B2AE35U + uint32_t(uint64_t(b) >> 32));
    h = mix32(h + uint32_t(c) * 0x27D4EB2FU + uint32_t(uint64_t(c) >> 32));
    return (h >> 8) * (1.0 / 16777216.0);
}

double surfaceNoise(uint32_t seed, double x, double y) {
    const double fx = std::floor(x), fy = std::floor(y);
    const int64_t ix = (int64_t)fx, iy = (int64_t)fy;
    const double tx = smooth01(x - fx), ty = smooth01(y - fy);
    const double a = surfaceHash(seed, ix, iy), b = surfaceHash(seed, ix + 1, iy);
    const double c = surfaceHash(seed, ix, iy + 1), d = surfaceHash(seed, ix + 1, iy + 1);
    return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
}

double surfaceFbm(uint32_t seed, double x, double y, int octaves) {
    double sum = 0, amp = 0.5, total = 0;
    for (int i = 0; i < octaves; ++i) {
        sum += surfaceNoise(seed + uint32_t(i) * 101, x, y) * amp;
        total += amp;
        x = x * 2.03 + 17.1;
        y = y * 2.03 - 9.7;
        amp *= 0.5;
    }
    return total > 0 ? sum / total : 0.5;
}

double surfacePattern(const SurfaceSpec& s, double x, double y) {
    const double sc = std::max(s.patternScale, 1e-3);
    x /= sc;
    y /= sc;
    switch (s.pattern) {
    case SurfaceSpec::Noise:
        return surfaceFbm(s.seed, x, y, 5);
    case SurfaceSpec::Stones: {
        // cells (Voronoi): a stone each, highest in its middle, the cracks between them low
        const double fx = std::floor(x), fy = std::floor(y);
        double f1 = 1e9, f2 = 1e9, top = 0.5;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const int64_t cx = (int64_t)fx + i, cy = (int64_t)fy + j;
                const double px = cx + 0.15 + 0.7 * surfaceHash(s.seed, cx, cy, 1), py = cy + 0.15 + 0.7 * surfaceHash(s.seed, cx, cy, 2);
                const double d = std::hypot(px - x, py - y);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                    top = surfaceHash(s.seed, cx, cy, 3);
                } else if (d < f2) {
                    f2 = d;
                }
            }
        const double dome = smooth01((f2 - f1) / 0.38);
        const double grain = surfaceFbm(s.seed + 7, x * 5, y * 5, 3);
        return std::clamp(std::sqrt(dome) * (0.62 + 0.38 * top) * (0.88 + 0.12 * grain), 0.0, 1.0);
    }
    case SurfaceSpec::Ripples:
        return 0.5 + 0.5 * std::sin(2 * kPi * (x + 0.7 * surfaceFbm(s.seed, x * 0.5, y * 0.5, 3)));
    default:
        return 0.5;
    }
}

size_t SurfaceOut::triangles() const {
    size_t n = 0;
    for (const auto& [f, t] : faceTris) n += t.size();
    for (const SurfacePiece& p : pieces) n += p.tris.size() / 3;
    return n;
}

namespace {
double displaceOf(const SurfaceMaterials& mats, int m) { return m >= 0 && mats.displace ? mats.displace(m) : 0.0; }
} // namespace

bool surfaceSideFront(const SurfaceMeshIn::FaceIn& f, const SurfaceMaterials& mats) {
    auto geo = [&](int m) {
        const SurfaceSpec* s = m >= 0 && mats.spec ? mats.spec(m) : nullptr;
        return (s && s->geometry()) || displaceOf(mats, m) > 0;
    };
    if (geo(f.front)) return true;
    if (geo(f.back)) return false;
    return f.normal.z >= -0.1;
}

bool surfaceNeeded(const SurfaceMeshIn& in, const SurfaceMaterials& mats) {
    if (!mats.spec) return false;
    std::unordered_set<int> seen;
    auto geo = [&](int m) {
        if (m < 0 || !seen.insert(m).second) return false;
        const SurfaceSpec* s = mats.spec(m);
        return (s && s->geometry()) || displaceOf(mats, m) > 0;
    };
    for (const auto& f : in.faces)
        if (geo(f.front) || geo(f.back)) return true;
    for (const auto& p : in.paint)
        for (const auto& [m, w] : p)
            if (w > 0 && geo(m)) return true;
    return false;
}

void generateSurface(const SurfaceMeshIn& in, const SurfaceMaterials& mats, SurfaceOut& out, const SurfaceLimits& lim) {
    out = SurfaceOut();
    if (!surfaceNeeded(in, mats)) return;
    const int nf = (int)in.faces.size();
    static const PaintList kNoPaint;
    auto paintOf = [&](int v) -> const PaintList& { return v >= 0 && v < (int)in.paint.size() ? in.paint[v] : kNoPaint; };
    auto specOf = [&](int m) -> const SurfaceSpec* { return m >= 0 && mats.spec ? mats.spec(m) : nullptr; };
    auto scaleListOf = [&](int v) -> const PaintList& { return v >= 0 && v < (int)in.paintScale.size() ? in.paintScale[v] : kNoPaint; };
    // what painted materials take of the face's own (surfaces painted on take nothing)
    auto paintedSum = [&](const PaintList& p) {
        float sum = 0;
        for (const auto& e : p)
            if (!mats.overlay || !mats.overlay(e.first)) sum += e.second;
        return sum;
    };

    // each face: its side, its material there, its triangles, the materials on it
    std::vector<char> front(nf, 1);
    std::vector<int> sideMat(nf, -1);
    std::vector<std::vector<int>> trisOf(nf);
    for (int t = 0; t < (int)in.tris.size(); ++t) {
        const int f = in.tris[t].face;
        if (f >= 0 && f < nf) trisOf[f].push_back(t);
    }
    std::vector<std::vector<int>> matsOn(nf);   // (the side's own first, then the painted ones)
    std::vector<double> detail(nf, 0);
    std::vector<char> relief(nf, 0);
    for (int f = 0; f < nf; ++f) {
        front[f] = surfaceSideFront(in.faces[f], mats);
        sideMat[f] = front[f] ? in.faces[f].front : in.faces[f].back;
        auto& ms = matsOn[f];
        ms.push_back(sideMat[f]);
        for (int t : trisOf[f])
            for (int v : in.tris[t].v)
                for (const auto& [m, w] : paintOf(v))
                    if (w > 0 && std::find(ms.begin(), ms.end(), m) == ms.end()) ms.push_back(m);
        // relief where a material that moves the surface really is (a weight of a tenth somewhere on the face; a
        // faint edge of a painted patch stays flat)
        for (int m : ms) {
            const SurfaceSpec* s = specOf(m);
            const double shaderCut = displaceOf(mats, m);   // (its shader moves it: cut, not moved here)
            if ((!s || !s->hasRelief()) && shaderCut <= 0) continue;
            float most = 0;
            for (int t : trisOf[f])
                for (int v : in.tris[t].v) {
                    const PaintList& P = paintOf(v);
                    most = std::max(most, m == sideMat[f] ? std::max(0.0f, 1.0f - paintedSum(P)) : weightOf(P, m));
                }
            if (m == sideMat[f] && trisOf[f].empty()) most = 1;
            if (most < 0.1f) continue;
            relief[f] = 1;
            double d = s && s->hasRelief() ? std::max(s->detail, 0.01) : 1e300;
            if (shaderCut > 0) d = std::min(d, std::max(shaderCut, 0.01));
            detail[f] = detail[f] > 0 ? std::min(detail[f], d) : d;
        }
    }

    // ---- relief: cut finely, then moved
    struct RV {
        Vec3 p;
        PaintList paint;
        PaintList scale;
    };
    struct RT {
        int v[3];
        int face;
        bool alive = true;
    };
    std::vector<RV> rv;
    std::vector<RT> rt;
    std::vector<PaintList> outScale;   // (by out.verts: the painted sizes there)
    std::unordered_map<int, int> ofOrig;
    std::vector<int> movedTo;   // (a cut vertex -> one of the vertices given out for it)
    std::unordered_map<uint64_t, std::vector<int>> et;
    std::unordered_set<uint64_t> hard;
    std::unordered_map<uint64_t, std::vector<int>> origEdgeFaces;   // (original edges: the faces on them)
    auto rvOf = [&](int v) {
        auto it = ofOrig.find(v);
        if (it != ofOrig.end()) return it->second;
        rv.push_back({in.verts[v], paintOf(v), scaleListOf(v)});
        return ofOrig[v] = (int)rv.size() - 1;
    };
    auto addTri = [&](int a, int b, int c, int face) {
        rt.push_back({{a, b, c}, face});
        const int id = (int)rt.size() - 1;
        et[ekey(a, b)].push_back(id);
        et[ekey(b, c)].push_back(id);
        et[ekey(c, a)].push_back(id);
        return id;
    };
    auto unlink = [&](int id) {
        const RT& t = rt[id];
        for (int k = 0; k < 3; ++k) {
            auto it = et.find(ekey(t.v[k], t.v[(k + 1) % 3]));
            if (it == et.end()) continue;
            auto& l = it->second;
            l.erase(std::remove(l.begin(), l.end(), id), l.end());
            if (l.empty()) et.erase(it);
        }
    };
    for (int f = 0; f < nf; ++f) {
        if (!relief[f]) continue;
        for (int t : trisOf[f]) {
            const auto& T = in.tris[t];
            int r[3];
            for (int k = 0; k < 3; ++k) r[k] = rvOf(T.v[k]);
            for (int k = 0; k < 3; ++k) {
                const int a = T.v[k], b = T.v[(k + 1) % 3];
                const int kind = in.edgeKind ? in.edgeKind(a, b) : 2;
                if (kind == 2) hard.insert(ekey(r[k], r[(k + 1) % 3]));
                if (kind == 1) {
                    auto& l = origEdgeFaces[ekey(a, b)];
                    if (std::find(l.begin(), l.end(), f) == l.end()) l.push_back(f);
                }
            }
            addTri(r[0], r[1], r[2], f);
        }
    }
    if (!rt.empty()) {
        std::unordered_map<uint64_t, int> mids;
        std::vector<int> stack(rt.size());
        std::iota(stack.begin(), stack.end(), 0);
        size_t alive = rt.size();
        auto len2 = [&](int a, int b) { return (rv[a].p - rv[b].p).length2(); };
        // Rivara's longest-edge bisection: a triangle is cut across its longest edge only when that edge is the
        // longest of the triangle beyond it too (else that one is cut first, along the path of longest edges), so
        // the triangles stay well shaped and every cut edge is cut for both sides (no cracks, no slivers).
        auto longest = [&](int id) {   // (ties broken by the edge's key: every triangle agrees which is longest)
            int e = 0;
            double best = -1;
            uint64_t bk = 0;
            for (int k = 0; k < 3; ++k) {
                const int a = rt[id].v[k], b = rt[id].v[(k + 1) % 3];
                const double l = len2(a, b);
                const uint64_t kk = ekey(a, b);
                if (l > best || (l == best && kk > bk)) best = l, e = k, bk = kk;
            }
            return std::make_pair(e, best);
        };
        auto bisect = [&](uint64_t key) {
            const int a = int(key >> 32), b = int(uint32_t(key));
            int m;
            if (auto it = mids.find(key); it != mids.end()) {
                m = it->second;
            } else {
                rv.push_back({(rv[a].p + rv[b].p) * 0.5, halfway(rv[a].paint, rv[b].paint), halfwayScale(rv[a].scale, rv[b].scale)});
                m = mids[key] = (int)rv.size() - 1;
            }
            if (hard.count(key)) {
                hard.insert(ekey(a, m));
                hard.insert(ekey(m, b));
            }
            const auto sharing = et.count(key) ? et[key] : std::vector<int>();
            for (int u : sharing) {
                if (!rt[u].alive) continue;
                const RT U = rt[u];
                int j = 0;
                for (int k = 0; k < 3; ++k)
                    if (ekey(U.v[k], U.v[(k + 1) % 3]) == key) j = k;
                const int x = U.v[j], y = U.v[(j + 1) % 3], c = U.v[(j + 2) % 3];
                unlink(u);
                rt[u].alive = false;
                stack.push_back(addTri(x, m, c, U.face));
                stack.push_back(addTri(m, y, c, U.face));
                ++alive;
            }
        };
        while (!stack.empty()) {
            if (alive >= lim.maxReliefTris) {
                out.truncated = true;
                break;
            }
            const int id = stack.back();
            if (!rt[id].alive) {
                stack.pop_back();
                continue;
            }
            const auto [e0, l0] = longest(id);
            const double L = detail[rt[id].face];
            if (l0 <= L * L) {
                stack.pop_back();
                continue;
            }
            // follow the longest edges to one that is the longest on both its sides, and cut it there
            int x = id;
            for (int guard = 0; guard < 4096; ++guard) {
                const int e = longest(x).first;
                const uint64_t key = ekey(rt[x].v[e], rt[x].v[(e + 1) % 3]);
                const auto& l = et[key];
                int u = -1;
                for (int t : l)
                    if (t != x && rt[t].alive) u = t;
                if (u < 0 || l.size() > 2) {
                    bisect(key);
                    break;
                }
                const int eu = longest(u).first;
                if (ekey(rt[u].v[eu], rt[u].v[(eu + 1) % 3]) == key) {
                    bisect(key);
                    break;
                }
                x = u;
            }
        }
        // what stays put: the edge of the moved part (an edge with one triangle) and hard edges
        std::vector<char> pinned(rv.size(), 0);
        for (const auto& [key, l] : et)
            if (l.size() == 1 || hard.count(key)) pinned[key >> 32] = pinned[uint32_t(key)] = 1;
        // faces joined across soft edges move together (one normal at a vertex they share)
        std::vector<int> group(nf);
        std::iota(group.begin(), group.end(), 0);
        std::function<int(int)> find = [&](int x) { return group[x] == x ? x : group[x] = find(group[x]); };
        for (const auto& [key, fs] : origEdgeFaces)
            for (size_t i = 1; i < fs.size(); ++i) group[find(fs[i])] = find(fs[0]);
        // which way each vertex moves, and from which face its height is read
        std::vector<Vec3> dir(rv.size());
        std::vector<int> firstFace(rv.size(), -1);
        for (const RT& t : rt) {
            if (!t.alive) continue;
            const Vec3 n = (rv[t.v[1]].p - rv[t.v[0]].p).cross(rv[t.v[2]].p - rv[t.v[0]].p) * (front[t.face] ? 1.0 : -1.0);
            for (int v : t.v) {
                dir[v] += n;
                if (firstFace[v] < 0) firstFace[v] = t.face;
            }
        }
        std::vector<double> disp(rv.size(), 0);
        std::vector<float> hn(rv.size(), 0.5f);
        for (size_t i = 0; i < rv.size(); ++i) {
            const int f = firstFace[i];
            if (f < 0) continue;
            dir[i] = dir[i].normalized();
            const PaintList& P = rv[i].paint;
            const float rest = std::max(0.0f, 1.0f - paintedSum(P));
            double d = 0, hs = 0, ws = 0;
            auto take = [&](int m, float w, bool painted) {
                const SurfaceSpec* s = specOf(m);
                if (!s || !s->hasRelief() || w <= 0) return;
                double h;
                const Vec2 uv = mats.uv(f, front[f], m, painted, rv[i].p);
                if (s->pattern != SurfaceSpec::HeightMap) {
                    const Vec2 tile = mats.tile ? mats.tile(m) : Vec2(1, 1);
                    h = surfacePattern(*s, uv.x * tile.x, uv.y * tile.y);
                } else {
                    const HeightImage* img = mats.height ? mats.height(m) : nullptr;
                    if (!img || !img->valid()) return;
                    h = img->at(uv.x, uv.y);
                }
                d += w * (h - s->midlevel) * s->relief;
                hs += w * h;
                ws += w;
            };
            take(sideMat[f], rest, false);
            for (const auto& [m, w] : P) take(m, w, true);
            hn[i] = float(hs + std::max(0.0, 1.0 - ws) * 0.5);
            if (!pinned[i]) disp[i] = d;
        }
        // the vertices given out: one per (cut vertex, faces moving together), so hard edges keep two normals
        std::unordered_map<uint64_t, uint32_t> pool;
        for (const RT& t : rt) {
            if (!t.alive) continue;
            uint32_t idx[3];
            for (int k = 0; k < 3; ++k) {
                const int v = t.v[k];
                const uint64_t key = (uint64_t(uint32_t(v)) << 32) | uint32_t(find(t.face));
                auto it = pool.find(key);
                if (it == pool.end()) {
                    SurfaceVertex sv;
                    sv.rest = rv[v].p;
                    sv.p = rv[v].p + dir[v] * disp[v];
                    sv.height = hn[v];
                    sv.seed = pinned[v] ? 1.0f : 0.0f;   // (Vertex.pinned, for a shader's displace())
                    out.verts.push_back(sv);
                    out.paint.push_back(rv[v].paint);
                    outScale.push_back(rv[v].scale);
                    it = pool.emplace(key, uint32_t(out.verts.size() - 1)).first;
                }
                idx[k] = it->second;
            }
            out.faceTris[t.face].push_back({idx[0], idx[1], idx[2]});
            const Vec3 n = (out.verts[idx[1]].p - out.verts[idx[0]].p).cross(out.verts[idx[2]].p - out.verts[idx[0]].p);
            for (uint32_t k : idx) out.verts[k].n += n;
        }
        for (auto& [f, tl] : out.faceTris) {
            out.reliefFront[f] = front[f];
            for (const auto& t : tl)
                for (uint32_t k : t) {
                    SurfaceVertex& sv = out.verts[k];
                    if (sv.n.length2() < 1e-24) sv.n = in.faces[f].normal;
                }
        }
        for (SurfaceVertex& sv : out.verts) sv.n = sv.n.normalized();
        movedTo.assign(rv.size(), -1);
        for (const auto& [key, idx] : pool)
            if (movedTo[key >> 32] < 0) movedTo[key >> 32] = (int)idx;
    }

    // ---- layers and things, face by face, on the (moved) surface
    size_t pieceTris = 0, things = 0, cards = 0;
    struct Corner {
        SurfaceVertex v;
        const PaintList* paint;
        const PaintList* scale;
    };
    std::vector<Corner> corners;
    for (int f = 0; f < nf; ++f) {
        bool wanted = false;
        for (int m : matsOn[f])
            if (const SurfaceSpec* s = specOf(m); s && (s->layers > 0 || !s->scatter.empty())) wanted = true;
        if (!wanted) continue;
        corners.clear();
        // layers lie on the face's own triangles (lifted where its relief moved their corners): many layers over
        // finely cut relief would be far too many triangles. Things stand on the relief itself.
        std::vector<Corner> coarse;
        for (int t : trisOf[f])
            for (int v : in.tris[t].v) {
                SurfaceVertex sv;
                sv.p = sv.rest = in.verts[v];
                sv.n = in.normal ? in.normal(v, f) : in.faces[f].normal;
                if (sv.n.length2() < 1e-24) sv.n = in.faces[f].normal;
                if (auto r = ofOrig.find(v); r != ofOrig.end() && r->second < (int)movedTo.size() && movedTo[r->second] >= 0) {
                    const SurfaceVertex& mv = out.verts[movedTo[r->second]];
                    sv.p = mv.p, sv.n = mv.n, sv.height = mv.height;
                }
                coarse.push_back({sv, &paintOf(v), &scaleListOf(v)});
            }
        if (auto it = out.faceTris.find(f); it != out.faceTris.end()) {
            for (const auto& t : it->second)
                for (uint32_t k : t) corners.push_back({out.verts[k], &out.paint[k], &outScale[k]});
        } else {
            for (int t : trisOf[f])
                for (int v : in.tris[t].v) {
                    SurfaceVertex sv;
                    sv.p = sv.rest = in.verts[v];
                    sv.n = in.normal ? in.normal(v, f) : in.faces[f].normal;
                    if (sv.n.length2() < 1e-24) sv.n = in.faces[f].normal;
                    corners.push_back({sv, &paintOf(v), &scaleListOf(v)});
                }
        }
        if (corners.empty()) continue;
        const bool fr = front[f];
        const double sign = fr ? 1.0 : -1.0;
        Vec3 pu, pv;
        planeBasis(in.faces[f].normal, pu, pv);
        // each material on it: the side's own (weighted by what isn't painted), then the painted ones
        for (size_t mi = 0; mi < matsOn[f].size(); ++mi) {
            const int m = matsOn[f][mi];
            const bool painted = mi > 0;
            const SurfaceSpec* s = specOf(m);
            if (!s || (s->layers <= 0 && s->scatter.empty())) continue;
            auto coverAt = [&](const Corner& c) {
                return painted ? weightOf(*c.paint, m) : std::max(0.0f, 1.0f - paintedSum(*c.paint));
            };
            if (s->layers > 0) {
                SurfacePiece pc;
                pc.kind = SurfacePiece::Layers;
                pc.face = f, pc.front = fr, pc.material = m, pc.painted = painted, pc.solid = false;
                const int N = std::min(s->layers, 64);
                const std::vector<Corner>& lc = coarse;
                for (size_t t = 0; t + 2 < lc.size(); t += 3) {
                    float c[3];
                    for (int k = 0; k < 3; ++k) c[k] = std::clamp(coverAt(lc[t + k]), 0.0f, 1.0f);
                    if (c[0] < 0.02f && c[1] < 0.02f && c[2] < 0.02f) continue;
                    if (pieceTris + N > lim.maxPieceTris) {
                        out.truncated = true;
                        break;
                    }
                    for (int k = 1; k <= N; ++k) {
                        const float layer = float(k) / N;
                        for (int q = 0; q < 3; ++q) {
                            const int j = fr ? q : 2 - q;   // (the back: wound the other way, to face its own way)
                            const Corner& cc = lc[t + j];
                            SurfaceVertex sv = cc.v;
                            sv.n = cc.v.n * sign;
                            sv.p = cc.v.p + sv.n * (s->layerHeight * layer);
                            sv.layer = layer;
                            sv.part = 1;
                            sv.cover = c[j];
                            pc.tris.push_back(sv);
                        }
                    }
                    pieceTris += N;
                }
                if (!pc.tris.empty()) out.pieces.push_back(std::move(pc));
            }
            for (size_t si = 0; si < s->scatter.size(); ++si) {
                const SurfaceScatter& S = s->scatter[si];
                if (S.density <= 0) continue;
                const uint32_t sd = mix32(S.seed * 0x9E3779B9U + s->seed * 0x85EBCA6BU + uint32_t(si) * 977U + uint32_t(m) * 31U);
                const double cell = 1.0 / std::sqrt(std::min(S.density, 400.0));
                const bool card = S.shape == SurfaceScatter::Tuft || S.shape == SurfaceScatter::Grass;
                SurfacePiece pc;
                pc.kind = SurfacePiece::Things;
                pc.face = f, pc.front = fr, pc.material = m, pc.painted = painted, pc.solid = !card;
                pc.tint = S.tint;
                pc.smooth = S.shape != SurfaceScatter::Rock;
                pc.cards = card;
                for (size_t t = 0; t + 2 < corners.size(); t += 3) {
                    const Corner* C[3] = {&corners[t], &corners[t + 1], &corners[t + 2]};
                    Vec2 q2[3];
                    for (int k = 0; k < 3; ++k) q2[k] = Vec2(C[k]->v.rest.dot(pu), C[k]->v.rest.dot(pv));
                    const double area = (q2[1] - q2[0]).cross(q2[2] - q2[0]);
                    if (std::fabs(area) < 1e-14) continue;
                    double x0 = std::min({q2[0].x, q2[1].x, q2[2].x}), x1 = std::max({q2[0].x, q2[1].x, q2[2].x});
                    double y0 = std::min({q2[0].y, q2[1].y, q2[2].y}), y1 = std::max({q2[0].y, q2[1].y, q2[2].y});
                    const int64_t i0 = (int64_t)std::floor(x0 / cell), i1 = (int64_t)std::floor(x1 / cell);
                    const int64_t j0 = (int64_t)std::floor(y0 / cell), j1 = (int64_t)std::floor(y1 / cell);
                    for (int64_t j = j0; j <= j1; ++j)
                        for (int64_t i = i0; i <= i1; ++i) {
                            if ((card ? cards >= lim.maxCards : things >= lim.maxThings) || pieceTris >= lim.maxPieceTris) {
                                out.truncated = true;
                                goto doneScatter;
                            }
                            const Vec2 q((i + 0.1 + 0.8 * surfaceHash(sd, i, j, 1)) * cell, (j + 0.1 + 0.8 * surfaceHash(sd, i, j, 2)) * cell);
                            // barycentric (a point is in one triangle: the cells are the plane's, not the triangle's)
                            const double b1 = (q - q2[0]).cross(q2[2] - q2[0]) / area;
                            const double b2 = (q2[1] - q2[0]).cross(q - q2[0]) / area;
                            const double b0 = 1 - b1 - b2;
                            if (b0 < 0 || b1 < 0 || b2 < 0) continue;
                            const double cov = b0 * coverAt(*C[0]) + b1 * coverAt(*C[1]) + b2 * coverAt(*C[2]);
                            double keep = cov;
                            if (S.clump > 0) {
                                const double sc = std::max(S.clumpScale, 0.05);
                                const double nz = surfaceFbm(sd + 5, q.x / sc, q.y / sc, 3);
                                keep *= (1 - S.clump) + S.clump * smooth01((nz - 0.5) * 5 + 0.5);
                            }
                            if (surfaceHash(sd, i, j, 3) >= keep) continue;
                            const Vec3 P = C[0]->v.p * b0 + C[1]->v.p * b1 + C[2]->v.p * b2;
                            Vec3 N = (C[0]->v.n * b0 + C[1]->v.n * b1 + C[2]->v.n * b2).normalized() * sign;
                            if (N.length2() < 0.5) N = in.faces[f].normal * sign;
                            const float H = float(C[0]->v.height * b0 + C[1]->v.height * b1 + C[2]->v.height * b2);
                            const double r4 = surfaceHash(sd, i, j, 4);
                            const double grow = painted ? std::clamp(b0 * scaleOf(*C[0]->scale, m) + b1 * scaleOf(*C[1]->scale, m) + b2 * scaleOf(*C[2]->scale, m), 0.05, 20.0) : 1.0;
                            const double size = (S.sizeMin + (std::max(S.sizeMax, S.sizeMin) - S.sizeMin) * r4 * r4) * grow;
                            const double yaw = surfaceHash(sd, i, j, 5) * 2 * kPi;
                            Vec3 T = (pu - N * pu.dot(N)).normalized();
                            if (T.length2() < 0.5) T = anyPerpendicular(N);
                            Vec3 B = N.cross(T);
                            const Vec3 T2 = T * std::cos(yaw) + B * std::sin(yaw);
                            B = N.cross(T2);
                            T = T2;
                            const float seed = float(surfaceHash(sd, i, j, 6));
                            const uint32_t is = mix32(sd ^ uint32_t(i * 73856093) ^ uint32_t(j * 19349663));
                            auto put = [&](const Vec3& p, const Vec3& n, float layer) {
                                SurfaceVertex sv;
                                sv.p = sv.rest = p;
                                sv.n = n;
                                sv.layer = layer;
                                sv.part = 2;
                                sv.seed = seed;
                                sv.height = H;
                                sv.cover = 1;
                                pc.tris.push_back(sv);
                            };
                            if (card) {
                                // a card: an upright quad on the ground, its blades the shader's. Its texture is the
                                // ground's where it stands (rest: its root), its normal the ground's (lit as the
                                // ground is: no darker or brighter patches where it turns from the sun)
                                auto quad = [&](const Vec3& dir, double w, double h, float sd2) {
                                    const Vec3 lean = N.cross(dir) * (h * 0.25 * (surfaceHash(sd2 * 4294967.0, i, j, 11) - 0.5));
                                    const Vec3 a = P - dir * (w / 2) - N * (h * 0.04), b = P + dir * (w / 2) - N * (h * 0.04);
                                    const Vec3 c = b + N * h + lean, d = a + N * h + lean;
                                    const Vec3 q[6] = {a, b, c, a, c, d};
                                    const float up[6] = {0, 0, 1, 0, 1, 1}, across[6] = {0, 1, 1, 0, 1, 0};
                                    for (int k = 0; k < 6; ++k) {
                                        SurfaceVertex sv;
                                        sv.p = q[k];
                                        sv.rest = P;
                                        sv.n = N;
                                        sv.layer = up[k];
                                        sv.part = 3;
                                        sv.seed = sd2;
                                        sv.height = across[k];
                                        sv.cover = 1;
                                        pc.tris.push_back(sv);
                                    }
                                    pieceTris += 2;
                                };
                                if (S.shape == SurfaceScatter::Grass) quad(T, size * 2.8, size, seed);   // (wide: thirty blades on it)
                                else
                                    for (int k = 0; k < 3; ++k)   // (a tuft: three crossed, narrower)
                                        quad(T * std::cos(k * kPi / 3) + B * std::sin(k * kPi / 3), size * 0.8, size,
                                             float(surfaceHash(sd, i, j, 20 + k)));
                                ++cards;
                                continue;
                            } else {
                                const bool rock = S.shape == SurfaceScatter::Rock;
                                const Ico& ico = rock ? icoSphere() : icosahedron();
                                const double sy = 0.7 + 0.3 * surfaceHash(sd, i, j, 8);
                                const double sz = rock ? 0.45 + 0.35 * surfaceHash(sd, i, j, 9) : 0.35 + 0.2 * surfaceHash(sd, i, j, 9);
                                const double rough = rock ? 0.32 : 0.12;
                                const double half = size / 2;
                                const Vec3 centre = P + N * (half * sz * (1 - 2 * std::clamp(S.sink, 0.0, 0.95)));
                                std::vector<Vec3> lp(ico.v.size()), wp(ico.v.size()), vn(ico.v.size());
                                for (size_t k = 0; k < ico.v.size(); ++k) {
                                    const Vec3& d = ico.v[k];
                                    const double r = 1 + rough * (noise3(is, d.x * 1.7 + 3.1, d.y * 1.7 - 1.3, d.z * 1.7 + 0.7) - 0.5) * 2;
                                    lp[k] = Vec3(d.x, d.y * sy, d.z * sz) * (r * half);
                                    wp[k] = centre + T * lp[k].x + B * lp[k].y + N * lp[k].z;
                                }
                                for (const auto& tf : ico.f) {
                                    const Vec3 n = (wp[tf[1]] - wp[tf[0]]).cross(wp[tf[2]] - wp[tf[0]]);
                                    for (int k : tf) vn[k] += n;
                                }
                                for (const auto& tf : ico.f) {
                                    const Vec3 fn = (wp[tf[1]] - wp[tf[0]]).cross(wp[tf[2]] - wp[tf[0]]).normalized();
                                    for (int k : tf) put(wp[k], rock ? fn : vn[k].normalized(), float((ico.v[k].z + 1) * 0.5));
                                }
                                pieceTris += ico.f.size();
                            }
                            ++things;
                        }
                }
            doneScatter:
                if (!pc.tris.empty()) out.pieces.push_back(std::move(pc));
            }
        }
    }
}

} // namespace animus
