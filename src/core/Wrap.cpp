// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Wrap.h"

#include "Parallel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

namespace animus {

namespace {

using Tri3 = std::array<Vec3, 3>;

Vec3 nearestOnTriangle(const Vec3& p, const Tri3& t) {
    // Ericson, Real-Time Collision Detection 5.1.5.
    const Vec3 &a = t[0], &b = t[1], &c = t[2];
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    const double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const Vec3 bp = p - b;
    const double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
    const Vec3 cp = p - c;
    const double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const double den = 1.0 / (va + vb + vc);
    return a + ab * (vb * den) + ac * (vc * den);
}

// The triangle meets the box (Akenine-Moller's separating axes).
bool meetsBox(const Vec3& centre, double half, const Tri3& tri) {
    const Vec3 v0 = tri[0] - centre, v1 = tri[1] - centre, v2 = tri[2] - centre;
    for (int i = 0; i < 3; ++i)
        if (std::min({v0[i], v1[i], v2[i]}) > half || std::max({v0[i], v1[i], v2[i]}) < -half) return false;
    const Vec3 e[3] = {v1 - v0, v2 - v1, v0 - v2};
    const Vec3 n = e[0].cross(e[1]);
    if (std::fabs(n.dot(v0)) > half * (std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z))) return false;
    for (const Vec3& ed : e)
        for (int k = 0; k < 3; ++k) {
            Vec3 axis;
            axis[k] = 1;
            axis = axis.cross(ed);
            const double r = half * (std::fabs(axis.x) + std::fabs(axis.y) + std::fabs(axis.z));
            if (r < 1e-30) continue;
            const double p0 = axis.dot(v0), p1 = axis.dot(v1), p2 = axis.dot(v2);
            if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
        }
    return true;
}

// Twice the area over the longest side: how far the triangle is from being a line.
double heightOf(const Vec3& a, const Vec3& b, const Vec3& c) {
    const double l = std::sqrt(std::max({(b - a).length2(), (c - b).length2(), (a - c).length2()}));
    return l > 0 ? (b - a).cross(c - a).length() / l : 0;
}

struct Quadric {   // the mean square distance to the planes put in, by their weights
    double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0, x = 0, y = 0, z = 0, c = 0, w = 0;
    void plane(const Vec3& n, double d, double k) {   // (n . p + d = 0)
        xx += k * n.x * n.x, xy += k * n.x * n.y, xz += k * n.x * n.z, yy += k * n.y * n.y, yz += k * n.y * n.z, zz += k * n.z * n.z;
        x += k * n.x * d, y += k * n.y * d, z += k * n.z * d, c += k * d * d, w += k;
    }
    void add(const Quadric& q) {
        xx += q.xx, xy += q.xy, xz += q.xz, yy += q.yy, yz += q.yz, zz += q.zz, x += q.x, y += q.y, z += q.z, c += q.c, w += q.w;
    }
    double at(const Vec3& p) const {
        const double v = p.x * (xx * p.x + 2 * xy * p.y + 2 * xz * p.z + 2 * x) + p.y * (yy * p.y + 2 * yz * p.z + 2 * y) + p.z * (zz * p.z + 2 * z) + c;
        return w > 0 ? std::max(0.0, v / w) : 0;
    }
    // The point where it is least, held near m where the planes leave it free.
    Vec3 best(const Vec3& m) const {
        const double r = w * 0.01;
        const double a = xx + r, b = xy, cc = xz, d = yy + r, e = yz, f = zz + r;
        const Vec3 q(-x + r * m.x, -y + r * m.y, -z + r * m.z);
        const double A = d * f - e * e, B = cc * e - b * f, C = b * e - cc * d, det = a * A + b * B + cc * C;
        if (!(std::fabs(det) > 1e-30)) return m;
        const double D = a * f - cc * cc, E = b * cc - a * e, F = a * d - b * b;
        return Vec3((A * q.x + B * q.y + C * q.z) / det, (B * q.x + D * q.y + E * q.z) / det, (C * q.x + E * q.y + F * q.z) / det);
    }
};

// Fewer triangles where the skin is flat within tol: edges drawn together to a point (Garland and Heckbert's quadric
// error), only where it stays one closed skin, no triangle turns over, and none gets thinner than `thin`.
void simplify(Skin& s, double tol, double thin) {
    const size_t nv = s.verts.size();
    std::vector<Quadric> q(nv);
    std::vector<std::vector<int>> at(nv);   // (each vertex's triangles; dead ones cleared as they are met)
    for (size_t t = 0; t < s.tris.size(); ++t)
        for (int v : s.tris[t]) at[size_t(v)].push_back(int(t));
    {
        // (all worked out from the origin of the model's own middle: far from it the squares lose their digits)
        Vec3 mid;
        for (const Vec3& v : s.verts) mid += v;
        mid = nv ? mid / double(nv) : mid;
        for (Vec3& v : s.verts) v = v - mid;
        parallelFor((nv + 4095) / 4096, [&](size_t b) {
            for (size_t v = b * 4096; v < std::min(nv, (b + 1) * 4096); ++v)
                for (int t : at[v]) {
                    const auto& T = s.tris[size_t(t)];
                    const Vec3 n = (s.verts[size_t(T[1])] - s.verts[size_t(T[0])]).cross(s.verts[size_t(T[2])] - s.verts[size_t(T[0])]);
                    const double l = n.length();
                    if (l > 0) q[v].plane(n / l, -n.dot(s.verts[size_t(T[0])]) / l, l);
                }
        });
        std::vector<char> dead(s.tris.size(), 0);
        std::vector<int> stampA(nv, 0), stampV(nv, 0);
        int stamp = 0;
        std::vector<int> ring;
        const double floor2 = thin;
        for (int pass = 0; pass < 24; ++pass) {
            const double limit = tol * tol * std::min(1.0, 0.02 * std::pow(1.6, pass));
            size_t done = 0;
            for (size_t t0 = 0; t0 < s.tris.size(); ++t0) {
                if (dead[t0]) continue;
                for (int k = 0; k < 3; ++k) {
                    const int u = s.tris[t0][size_t(k)], v = s.tris[t0][size_t((k + 1) % 3)];
                    if (u > v || stampV[size_t(u)] == pass + 1 || stampV[size_t(v)] == pass + 1) continue;   // (one a pass: spread evenly)
                    Quadric Q = q[size_t(u)];
                    Q.add(q[size_t(v)]);
                    const Vec3 &pu = s.verts[size_t(u)], &pv = s.verts[size_t(v)], half = (pu + pv) * 0.5;
                    Vec3 x = Q.best(half);
                    double cost = Q.at(x);
                    if ((x - half).length2() > (pu - pv).length2() || cost > limit) x = half, cost = Q.at(x);
                    if (cost > limit) continue;
                    // the two share just the corners across their edge
                    ++stamp;
                    int shared = 0;
                    size_t rings = 0;
                    ring.clear();
                    for (int t : at[size_t(u)])
                        if (!dead[size_t(t)])
                            for (int w : s.tris[size_t(t)])
                                if (w != u && stampA[size_t(w)] != stamp) stampA[size_t(w)] = stamp, ++rings;
                    for (int t : at[size_t(v)])
                        if (!dead[size_t(t)])
                            for (int w : s.tris[size_t(t)])
                                if (w != v && w != u && std::find(ring.begin(), ring.end(), w) == ring.end()) ring.push_back(w), shared += stampA[size_t(w)] == stamp;
                    if (shared != 2 || rings + ring.size() < 7 || rings + ring.size() > 28) continue;   // (7: not a tetrahedron's)
                    bool ok = true;
                    for (int side = 0; side < 2 && ok; ++side) {
                        const int a = side ? v : u, b = side ? u : v;
                        for (int t : at[size_t(a)]) {
                            const auto& T = s.tris[size_t(t)];
                            if (dead[size_t(t)] || T[0] == b || T[1] == b || T[2] == b) continue;
                            Vec3 p[3], r[3];
                            for (int c = 0; c < 3; ++c) p[c] = r[c] = s.verts[size_t(T[size_t(c)])], r[c] = T[size_t(c)] == a ? x : r[c];
                            const Vec3 n0 = (p[1] - p[0]).cross(p[2] - p[0]), n1 = (r[1] - r[0]).cross(r[2] - r[0]);
                            if (n0.dot(n1) < 0.7 * n0.length() * n1.length() || heightOf(r[0], r[1], r[2]) < std::min(floor2, heightOf(p[0], p[1], p[2]))) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) continue;
                    std::vector<int>& A = at[size_t(u)];
                    std::erase_if(A, [&](int t) { return dead[size_t(t)]; });
                    for (int t : at[size_t(v)]) {
                        if (dead[size_t(t)]) continue;
                        auto& T = s.tris[size_t(t)];
                        if (T[0] == u || T[1] == u || T[2] == u) {
                            dead[size_t(t)] = 1;
                            continue;
                        }
                        for (int& w : T)
                            if (w == v) w = u;
                        A.push_back(t);
                    }
                    std::erase_if(A, [&](int t) { return dead[size_t(t)]; });
                    at[size_t(v)] = {};
                    s.verts[size_t(u)] = x;
                    q[size_t(u)] = Q;
                    stampV[size_t(u)] = stampV[size_t(v)] = pass + 1;
                    ++done;
                    break;
                }
            }
            if (pass > 10 && done * 200 < s.tris.size()) break;
        }
        for (Vec3& v : s.verts) v = v + mid;
        std::vector<std::array<int, 3>> kept;
        for (size_t t = 0; t < s.tris.size(); ++t)
            if (!dead[t]) kept.push_back(s.tris[t]);
        s.tris = std::move(kept);
    }
    std::vector<int> to(nv, -1);
    std::vector<Vec3> verts;
    for (auto& T : s.tris)
        for (int& v : T) {
            if (to[size_t(v)] < 0) to[size_t(v)] = int(verts.size()), verts.push_back(s.verts[size_t(v)]);
            v = to[size_t(v)];
        }
    s.verts = std::move(verts);
}

class Wrapper {
public:
    Wrapper(const std::vector<Tri3>& tris, const WrapParams& p) : tris_(tris) {
        Vec3 mn(1e300, 1e300, 1e300), mx = -mn;
        for (const Tri3& t : tris)
            for (const Vec3& v : t)
                for (int k = 0; k < 3; ++k) mn[k] = std::min(mn[k], v[k]), mx[k] = std::max(mx[k], v[k]);
        const Vec3 ext = mx - mn;
        const double longest = std::max({ext.x, ext.y, ext.z, kTol * 100});
        reach_ = std::clamp(p.openings / 2, 0.0, 12.0);
        pad_ = int(std::ceil(reach_)) + 3;
        cell_ = std::max(longest / std::clamp(p.detail, 8, 1000), kTol * 4);
        for (;;) {
            for (int k = 0; k < 3; ++k) n_[k] = int(std::ceil(ext[k] / cell_)) + 1 + 2 * pad_;
            if (double(n_[0]) * n_[1] * n_[2] <= 48e6) break;
            cell_ *= 1.03, limited = true;
        }
        origin_ = mn - Vec3(1, 1, 1) * ((pad_ + 0.37) * cell_);   // (off the round numbers models are drawn at)
        total_ = size_t(n_[0]) * size_t(n_[1]) * size_t(n_[2]);
        layer_ = size_t(n_[0]) * size_t(n_[1]);
    }

    bool run(Skin& out) {
        voxelize();
        findOutside();
        if (!settle()) return false;
        sampleOutside();
        makeSkin(out);
        if (out.tris.empty()) return false;
        simplify(out, eps() * 0.6, kTol * 2);
        part(out);
        out.from.assign(out.tris.size(), -1);
        parallelFor(out.tris.size() / 1024 + 1, [&](size_t b) {
            for (size_t t = b * 1024; t < std::min(out.tris.size(), (b + 1) * 1024); ++t) {
                const auto& T = out.tris[t];
                Vec3 p;
                nearest((out.verts[size_t(T[0])] + out.verts[size_t(T[1])] + out.verts[size_t(T[2])]) / 3.0, p, out.from[t]);
            }
        });
        return true;
    }
    bool limited = false;

private:
    // How far the skin lies outside the surface: enough that a sheet's two sides stay apart.
    double eps() const { return std::max(cell_ * 0.06, kTol * 3); }
    Vec3 centre(size_t c) const {
        return origin_ + Vec3(double(c % size_t(n_[0])) + 0.5, double(c / size_t(n_[0]) % size_t(n_[1])) + 0.5, double(c / layer_) + 0.5) * cell_;
    }
    int cellAt(double v, int k) const { return std::clamp(int(std::floor((v - origin_[k]) / cell_)), 0, n_[k] - 1); }

    // The cells the triangles pass through, and which pass through each.
    void voxelize() {
        const size_t nz = size_t(n_[2]);
        std::vector<std::vector<uint32_t>> bySlab(nz);
        for (size_t t = 0; t < tris_.size(); ++t) {
            const Tri3& T = tris_[t];
            const int a = cellAt(std::min({T[0].z, T[1].z, T[2].z}), 2), b = cellAt(std::max({T[0].z, T[1].z, T[2].z}), 2);
            for (int k = a; k <= b; ++k) bySlab[size_t(k)].push_back(uint32_t(t));
        }
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> hits(nz);
        parallelFor(nz, [&](size_t k) {
            for (uint32_t t : bySlab[k]) {
                const Tri3& T = tris_[t];
                const int i0 = cellAt(std::min({T[0].x, T[1].x, T[2].x}), 0), i1 = cellAt(std::max({T[0].x, T[1].x, T[2].x}), 0);
                const int j0 = cellAt(std::min({T[0].y, T[1].y, T[2].y}), 1), j1 = cellAt(std::max({T[0].y, T[1].y, T[2].y}), 1);
                for (int j = j0; j <= j1; ++j)
                    for (int i = i0; i <= i1; ++i) {
                        const uint32_t c = uint32_t(i) + uint32_t(n_[0]) * uint32_t(j);
                        if (meetsBox(centre(c + layer_ * k), cell_ * 0.5 * (1 + 1e-9), T)) hits[k].push_back({c, t});
                    }
            }
            std::sort(hits[k].begin(), hits[k].end());
        });
        start_.assign(total_ + 1, 0);
        std::vector<uint32_t> base(nz + 1, 0);
        for (size_t k = 0; k < nz; ++k) base[k + 1] = base[k] + uint32_t(hits[k].size());
        list_.resize(base[nz]);
        state_.assign(total_, 0);
        parallelFor(nz, [&](size_t k) {
            size_t h = 0;
            for (size_t c = 0; c < layer_; ++c) {
                start_[k * layer_ + c] = base[k] + uint32_t(h);
                while (h < hits[k].size() && hits[k][h].first == c) list_[base[k] + h] = hits[k][h].second, state_[k * layer_ + c] = kWall, ++h;
            }
        });
        start_[total_] = base[nz];
    }

    // near[c]: a cell with `what` lies within reach_ of it (between centres).
    std::vector<uint8_t> within(uint8_t what) const {
        const int R = int(std::floor(reach_));
        const int limit = int(std::floor(reach_ * reach_ + 1e-9));
        std::vector<uint8_t> a(total_), b(total_);
        const size_t nz = size_t(n_[2]);
        const uint8_t far255 = 255;
        parallelFor(nz, [&](size_t k) {
            for (size_t j = 0; j < size_t(n_[1]); ++j) {
                const size_t row = k * layer_ + j * size_t(n_[0]);
                for (int i = 0; i < n_[0]; ++i) {
                    int best = far255;
                    for (int d = -R; d <= R; ++d)
                        if (i + d >= 0 && i + d < n_[0] && state_[row + size_t(i + d)] == what) best = std::min(best, d * d);
                    a[row + size_t(i)] = uint8_t(best);
                }
            }
            for (int j = 0; j < n_[1]; ++j)
                for (size_t i = 0; i < size_t(n_[0]); ++i) {
                    int best = far255;
                    for (int d = -R; d <= R; ++d)
                        if (j + d >= 0 && j + d < n_[1]) best = std::min(best, a[k * layer_ + size_t(j + d) * size_t(n_[0]) + i] + d * d);
                    b[k * layer_ + size_t(j) * size_t(n_[0]) + i] = uint8_t(best);
                }
        });
        parallelFor(nz, [&](size_t k) {
            for (size_t c = 0; c < layer_; ++c) {
                int best = far255;
                for (int d = -R; d <= R; ++d)
                    if (int(k) + d >= 0 && int(k) + d < n_[2]) best = std::min(best, b[size_t(int(k) + d) * layer_ + c] + d * d);
                a[k * layer_ + c] = best <= limit;
            }
        });
        return a;
    }

    // Where the ball gets to from outside, and all it covers there.
    void findOutside() {
        const std::vector<uint8_t> tight = within(kWall);
        std::vector<uint32_t> queue;
        auto visit = [&](size_t c) {
            if (tight[c] || state_[c]) return;
            state_[c] = kBall;
            queue.push_back(uint32_t(c));
        };
        visit(0);   // (the grid's rim is clear all round: one corner reaches the rest)
        const size_t sx = 1, sy = size_t(n_[0]), sz = layer_;
        for (size_t q = 0; q < queue.size(); ++q) {
            const size_t c = queue[q], i = c % sy, j = c / sy % size_t(n_[1]), k = c / sz;
            if (i > 0) visit(c - sx);
            if (i + 1 < size_t(n_[0])) visit(c + sx);
            if (j > 0) visit(c - sy);
            if (j + 1 < size_t(n_[1])) visit(c + sy);
            if (k > 0) visit(c - sz);
            if (k + 1 < size_t(n_[2])) visit(c + sz);
        }
        std::vector<uint8_t> open = within(kBall);
        // A layer the ball just misses (its centre goes by whole cells) is outside too, not a gap left before a wall.
        std::vector<uint8_t> more(total_, 0);
        parallelFor(size_t(n_[2]), [&](size_t k) {
            if (k == 0 || k + 1 == size_t(n_[2])) return;
            for (size_t j = 1; j + 1 < size_t(n_[1]); ++j)
                for (size_t i = 1; i + 1 < size_t(n_[0]); ++i) {
                    const size_t c = k * layer_ + j * sy + i;
                    if (open[c] || state_[c] == kWall) continue;
                    for (const auto& [a, b] : {std::pair{c - sx, c + sx}, {c - sy, c + sy}, {c - sz, c + sz}})
                        more[c] |= (open[a] && state_[b] == kWall) || (open[b] && state_[a] == kWall);
                }
        });
        parallelFor(size_t(n_[2]), [&](size_t k) {
            for (size_t c = k * layer_; c < (k + 1) * layer_; ++c) state_[c] = state_[c] != kWall && (open[c] || more[c]) ? kOut : kIn;
        });
    }

    // Cells that meet only along an edge or at a corner would make the skin touch itself there: the space between
    // them is filled till none do. (A cube of eight cells has then one piece of skin in it at most.)
    static int unsettled(unsigned in) {   // (the one to fill, of the cube's; -1: none)
        static const int faces[6][4] = {{0, 1, 3, 2}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 3, 7, 5}};
        for (const auto& f : faces) {
            const bool a = in >> f[0] & 1, b = in >> f[1] & 1, c = in >> f[2] & 1, d = in >> f[3] & 1;
            if (a == c && b == d && a != b) return a ? f[1] : f[0];
        }
        for (int c = 0; c < 4; ++c) {
            const unsigned pair = 1u << c | 1u << (7 - c);
            if (in == pair) return c ^ 1;
            if (in == (0xFFu & ~pair)) return c;
        }
        return -1;
    }
    unsigned cube(size_t c) const {   // (its eight cells: c the lowest)
        const size_t sy = size_t(n_[0]), sz = layer_;
        const size_t at[8] = {c, c + 1, c + sy, c + sy + 1, c + sz, c + sz + 1, c + sz + sy, c + sz + sy + 1};
        unsigned in = 0;
        for (unsigned b = 0; b < 8; ++b) in |= unsigned(state_[at[b]] == kIn) << b;
        return in;
    }
    bool settle() {
        const size_t sy = size_t(n_[0]), sz = layer_, cubes = size_t(n_[2]) - 1;
        std::vector<std::vector<uint32_t>> bad(cubes);
        parallelFor(cubes, [&](size_t k) {
            for (size_t j = 0; j + 1 < size_t(n_[1]); ++j)
                for (size_t i = 0; i + 1 < sy; ++i)
                    if (const size_t c = k * sz + j * sy + i; unsettled(cube(c)) >= 0) bad[k].push_back(uint32_t(c));
        });
        std::vector<uint32_t> work;
        for (auto& b : bad) work.insert(work.end(), b.begin(), b.end());
        while (!work.empty()) {
            const size_t c = work.back();
            const int f = unsettled(cube(c));
            if (f < 0) {
                work.pop_back();
                continue;
            }
            const size_t cell = c + size_t(f & 1) + (f & 2 ? sy : 0) + (f & 4 ? sz : 0);
            const size_t i = cell % sy, j = cell / sy % size_t(n_[1]), k = cell / sz;
            if (i < 1 || j < 1 || k < 1 || i + 1 >= sy || j + 1 >= size_t(n_[1]) || k + 1 >= size_t(n_[2])) return false;   // (never: the rim is far)
            state_[cell] = kIn;
            for (int b = 0; b < 8; ++b) work.push_back(uint32_t(cell - size_t(b & 1) - (b & 2 ? sy : 0) - (b & 4 ? sz : 0)));
        }
        return true;
    }

    // The nearest point of the triangles to q, where one is within some two and a half cells.
    bool nearest(const Vec3& q, Vec3& p, int& tri) const {
        const int c[3] = {cellAt(q.x, 0), cellAt(q.y, 1), cellAt(q.z, 2)};
        double best = 1e300;
        for (int ring = 0; ring <= 2; ++ring) {
            for (int dz = -ring; dz <= ring; ++dz)
                for (int dy = -ring; dy <= ring; ++dy)
                    for (int dx = -ring; dx <= ring; ++dx) {
                        if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != ring) continue;
                        const int i = c[0] + dx, j = c[1] + dy, k = c[2] + dz;
                        if (i < 0 || j < 0 || k < 0 || i >= n_[0] || j >= n_[1] || k >= n_[2]) continue;
                        const size_t at = size_t(k) * layer_ + size_t(j) * size_t(n_[0]) + size_t(i);
                        for (uint32_t h = start_[at]; h < start_[at + 1]; ++h) {
                            const Vec3 x = nearestOnTriangle(q, tris_[list_[h]]);
                            const double d = (x - q).length2();
                            if (d < best) best = d, p = x, tri = int(list_[h]);
                        }
                    }
            if (best <= ring * ring * cell_ * cell_) break;   // (nothing further out can be nearer)
        }
        return best < 1e300;
    }

    // For each outside cell next to the inside: the surface it sees, as a plane (from its own side: of two sheets close
    // together, each side finds its own).
    void sampleOutside() {
        sample_.assign(total_, UINT32_MAX);
        std::vector<std::vector<uint32_t>> cells{size_t(n_[2])};
        parallelFor(size_t(n_[2]) - 1, [&](size_t k) {
            if (k == 0) return;
            for (size_t j = 1; j + 1 < size_t(n_[1]); ++j)
                for (size_t i = 1; i + 1 < size_t(n_[0]); ++i) {
                    const size_t c = k * layer_ + j * size_t(n_[0]) + i;
                    if (state_[c] != kOut) continue;
                    bool by = false;
                    for (int dz = -1; dz <= 1 && !by; ++dz)
                        for (int dy = -1; dy <= 1 && !by; ++dy)
                            for (int dx = -1; dx <= 1 && !by; ++dx)
                                by = state_[size_t(ptrdiff_t(c) + dx + dy * ptrdiff_t(n_[0]) + dz * ptrdiff_t(layer_))] == kIn;
                    if (by) cells[k].push_back(uint32_t(c));
                }
        });
        size_t n = 0;
        std::vector<size_t> base;
        for (const auto& c : cells) base.push_back(n), n += c.size();
        point_.resize(n), normal_.resize(n);
        parallelFor(cells.size(), [&](size_t k) {
            for (size_t i = 0; i < cells[k].size(); ++i) {
                const size_t s = base[k] + i;
                sample_[cells[k][i]] = uint32_t(s);
                const Vec3 q = centre(cells[k][i]);
                Vec3 p;
                int tri = -1;
                normal_[s] = Vec3();
                if (!nearest(q, p, tri)) continue;
                const double d = (q - p).length();
                if (d < 1e-12 || d > 2.5 * cell_) continue;
                normal_[s] = (q - p) / d;
                point_[s] = p + normal_[s] * eps();
            }
        });
    }

    // A vertex for each corner of the grid where inside and outside meet, a square for each two such cells side by
    // side; the vertices then drawn onto the surface.
    void makeSkin(Skin& out) {
        const size_t sy = size_t(n_[0]), sz = layer_, nk = size_t(n_[2]) - 1;
        std::vector<std::vector<uint32_t>> cubes(nk);
        parallelFor(nk, [&](size_t k) {
            for (size_t j = 0; j + 1 < size_t(n_[1]); ++j)
                for (size_t i = 0; i + 1 < sy; ++i) {
                    const size_t c = k * sz + j * sy + i;
                    if (const unsigned in = cube(c); in && in != 0xFF) cubes[k].push_back(uint32_t(c));
                }
        });
        std::vector<uint32_t> all;
        for (auto& c : cubes) all.insert(all.end(), c.begin(), c.end()), c = {};
        const size_t nv = all.size();
        std::vector<Vec3> corner(nv);
        std::vector<char> free(nv, 0);
        std::vector<Vec3> flat(nv);   // (its normal, where all it sees is one smooth surface; else none)
        out = Skin();
        out.verts.resize(nv);
        parallelFor(nv / 1024 + 1, [&](size_t b) {
            for (size_t v = b * 1024; v < std::min(nv, (b + 1) * 1024); ++v) {
                const size_t c = all[v];
                const Vec3 at = corner[v] = centre(c) + Vec3(0.5, 0.5, 0.5) * cell_;
                Quadric q;
                Vec3 mid, sum;
                double least = 1;
                int n = 0;
                for (size_t o : {c, c + 1, c + sy, c + sy + 1, c + sz, c + sz + 1, c + sz + sy, c + sz + sy + 1}) {
                    if (state_[o] != kOut || sample_[o] == UINT32_MAX) continue;
                    const size_t s = sample_[o];
                    if (normal_[s].length2() < 0.5) continue;
                    const Vec3 p = point_[s] - at;
                    if (p.length2() > 6 * cell_ * cell_) continue;
                    q.plane(normal_[s], -normal_[s].dot(p), 1);
                    mid += p, sum += normal_[s], ++n;
                }
                free[v] = n == 0;
                sum = sum.length2() > 1e-12 ? sum.normalized() : Vec3();
                for (size_t o : {c, c + 1, c + sy, c + sy + 1, c + sz, c + sz + 1, c + sz + sy, c + sz + sy + 1})
                    if (state_[o] == kOut && sample_[o] != UINT32_MAX && normal_[sample_[o]].length2() > 0.5) least = std::min(least, normal_[sample_[o]].dot(sum));
                if (n && least > 0.97) flat[v] = sum;
                Vec3 x = n ? q.best(mid / double(n)) : Vec3();
                for (int k = 0; k < 3; ++k) x[k] = std::clamp(x[k], -1.05 * cell_, 1.05 * cell_);
                out.verts[v] = at + x;
            }
        });
        // (the numbers of the vertices, by their cubes: in the samples' place, no longer needed)
        sample_.assign(total_, UINT32_MAX);
        for (size_t v = 0; v < nv; ++v) sample_[all[v]] = uint32_t(v);
        std::vector<std::vector<std::array<int, 4>>> squares(nk);
        parallelFor(nk, [&](size_t k) {
            if (k == 0) return;
            for (size_t j = 1; j + 1 < size_t(n_[1]); ++j)
                for (size_t i = 1; i + 1 < sy; ++i) {
                    const size_t c = k * sz + j * sy + i;
                    const size_t step[3] = {1, sy, sz};
                    for (int a = 0; a < 3; ++a) {
                        const size_t o = c + step[a];
                        if (state_[c] == state_[o]) continue;
                        const size_t u = step[(a + 1) % 3], w = step[(a + 2) % 3];   // (the four cubes round the two cells)
                        std::array<int, 4> f{int(sample_[c - u - w]), int(sample_[c - w]), int(sample_[c]), int(sample_[c - u])};
                        if (state_[c] != kIn) std::swap(f[1], f[3]);
                        squares[k].push_back(f);
                    }
                }
        });
        std::vector<std::array<int, 4>> quads;
        for (auto& s : squares) quads.insert(quads.end(), s.begin(), s.end()), s = {};
        // Over an opening there is nothing to draw it to: smooth, from its rim.
        if (std::find(free.begin(), free.end(), 1) != free.end()) {
            std::vector<Vec3> sum(nv);
            std::vector<int> count(nv);
            for (int round = 0; round < 60; ++round) {
                std::fill(sum.begin(), sum.end(), Vec3());
                std::fill(count.begin(), count.end(), 0);
                for (const auto& f : quads)
                    for (size_t k = 0; k < 4; ++k) {
                        const size_t a = size_t(f[k]), b = size_t(f[(k + 1) % 4]);
                        if (free[a]) sum[a] += out.verts[b], ++count[a];
                        if (free[b]) sum[b] += out.verts[a], ++count[b];
                    }
                for (size_t v = 0; v < nv; ++v)
                    if (free[v] && count[v]) out.verts[v] = sum[v] / double(count[v]);
            }
        }
        // Corners a step of the grid apart along the surface's normal were drawn onto the same place: on smooth surfaces
        // they are spread evenly over it (each to the middle of its neighbours, then onto the surface again).
        {
            std::vector<Vec3> sum(nv);
            std::vector<int> count(nv);
            for (int round = 0; round < 4; ++round) {
                std::fill(sum.begin(), sum.end(), Vec3());
                std::fill(count.begin(), count.end(), 0);
                for (const auto& f : quads)
                    for (size_t k = 0; k < 4; ++k) {
                        const size_t a = size_t(f[k]), b = size_t(f[(k + 1) % 4]);
                        sum[a] += out.verts[b], ++count[a], sum[b] += out.verts[a], ++count[b];
                    }
                parallelFor(nv / 1024 + 1, [&](size_t b) {
                    for (size_t v = b * 1024; v < std::min(nv, (b + 1) * 1024); ++v) {
                        if (flat[v].length2() < 0.5 || !count[v]) continue;
                        Vec3 to = sum[v] / double(count[v]) - out.verts[v];
                        to = to - flat[v] * to.dot(flat[v]);
                        const Vec3 x = out.verts[v] + to * 0.7, eye = x + flat[v] * (cell_ * 0.7);
                        Vec3 p;
                        int tri;
                        if (!nearest(eye, p, tri)) continue;
                        const Vec3 d = eye - p;
                        const double l = d.length();
                        if (l < 1e-12 || d.dot(flat[v]) < 0.95 * l || (p - x).length() > cell_ * 0.5) continue;
                        sum[v] = p + d * (eps() / l);
                        count[v] = -1;
                    }
                });
                for (size_t v = 0; v < nv; ++v)
                    if (count[v] < 0) out.verts[v] = sum[v];
            }
        }
        // Drawn too far, triangles turn over: such corners go back towards the grid's, where none do. (Those shrunk to
        // next to nothing are simplify's: it draws their short sides together.)
        std::vector<char> back(nv);
        auto cut = [&](const std::array<int, 4>& f, std::array<int, 3>& a, std::array<int, 3>& b) {   // (along its shorter diagonal)
            const auto& V = out.verts;
            if ((V[size_t(f[0])] - V[size_t(f[2])]).length2() <= (V[size_t(f[1])] - V[size_t(f[3])]).length2()) a = {f[0], f[1], f[2]}, b = {f[0], f[2], f[3]};
            else a = {f[0], f[1], f[3]}, b = {f[1], f[2], f[3]};
        };
        for (int round = 0; round < 40; ++round) {
            std::fill(back.begin(), back.end(), 0);
            bool any = false;
            for (const auto& f : quads) {
                const Vec3 face = (corner[size_t(f[1])] - corner[size_t(f[0])]).cross(corner[size_t(f[2])] - corner[size_t(f[0])]);
                std::array<int, 3> t[2];
                cut(f, t[0], t[1]);
                for (const auto& T : t) {
                    const Vec3 &p = out.verts[size_t(T[0])], &q = out.verts[size_t(T[1])], &r = out.verts[size_t(T[2])];
                    const Vec3 n = (q - p).cross(r - p);
                    if (heightOf(p, q, r) < cell_ * 0.02 || n.dot(face) > -0.3 * n.length() * face.length()) continue;
                    any = true;
                    for (int v : T) back[size_t(v)] = 1;
                }
            }
            if (!any) break;
            for (size_t v = 0; v < nv; ++v)
                if (back[v]) out.verts[v] = round < 30 ? out.verts[v] + (corner[v] - out.verts[v]) * 0.2 : corner[v];
        }
        out.tris.reserve(quads.size() * 2);
        for (const auto& f : quads) {
            std::array<int, 3> a, b;
            cut(f, a, b);
            out.tris.push_back(a), out.tris.push_back(b);
        }
        dropSpecks(out);
        state_ = {}, sample_ = {}, point_ = {}, normal_ = {};
    }

    // What is left of triangles without any area: a corner of each a hair out, so that every one is a face.
    static void part(Skin& s) {
        for (int round = 0; round < 20; ++round) {
            bool any = false;
            for (size_t t = 0; t < s.tris.size(); ++t) {
                const auto& T = s.tris[t];
                if (heightOf(s.verts[size_t(T[0])], s.verts[size_t(T[1])], s.verts[size_t(T[2])]) > kTol * 0.5) continue;
                any = true;
                uint32_t h = uint32_t(t) * 2654435761u + uint32_t(round) * 40503u;   // (always the same way for the same model)
                for (int k = 0; k < 3; ++k, h = h * 1664525u + 1013904223u) s.verts[size_t(T[size_t(round % 3)])][k] += (double(h >> 8) / double(1u << 24) - 0.5) * kTol * 4;
            }
            if (!any) break;
        }
    }

    // Bits of dust round the model, no more than a few cells across, are no part of the solid.
    void dropSpecks(Skin& s) const {
        std::vector<int> up(s.verts.size());
        for (size_t i = 0; i < up.size(); ++i) up[i] = int(i);
        auto root = [&](int v) {
            while (up[size_t(v)] != v) v = up[size_t(v)] = up[size_t(up[size_t(v)])];
            return v;
        };
        for (const auto& T : s.tris) up[size_t(root(T[0]))] = root(T[1]), up[size_t(root(T[1]))] = root(T[2]);
        std::unordered_map<int, std::pair<Vec3, Vec3>> box;
        for (size_t v = 0; v < s.verts.size(); ++v) {
            auto [it, fresh] = box.try_emplace(root(int(v)), s.verts[v], s.verts[v]);
            for (int k = 0; k < 3 && !fresh; ++k)
                it->second.first[k] = std::min(it->second.first[k], s.verts[v][k]), it->second.second[k] = std::max(it->second.second[k], s.verts[v][k]);
        }
        double biggest = 0;
        for (const auto& [r, b] : box) biggest = std::max(biggest, (b.second - b.first).length());
        const double least = std::min(4 * cell_, biggest * 0.5);
        std::erase_if(s.tris, [&](const std::array<int, 3>& T) {
            const auto& b = box.at(root(T[0]));
            return (b.second - b.first).length() < least;
        });
    }

    static constexpr uint8_t kWall = 1, kBall = 2, kOut = 3, kIn = 4;
    const std::vector<Tri3>& tris_;
    Vec3 origin_;
    double cell_ = 0, reach_ = 0;
    int n_[3] = {0, 0, 0}, pad_ = 0;
    size_t total_ = 0, layer_ = 0;
    std::vector<uint8_t> state_;
    std::vector<uint32_t> start_, list_, sample_;
    std::vector<Vec3> point_, normal_;
};

} // namespace

bool closedSkin(const Skin& s) {
    std::unordered_set<uint64_t> half;
    half.reserve(s.tris.size() * 6);
    std::vector<int> count(s.verts.size(), 0), any(s.verts.size(), -1);
    for (size_t t = 0; t < s.tris.size(); ++t) {
        const auto& T = s.tris[t];
        if (T[0] == T[1] || T[1] == T[2] || T[0] == T[2]) return false;
        for (size_t k = 0; k < 3; ++k) {
            if (!half.insert(uint64_t(uint32_t(T[k])) << 32 | uint32_t(T[(k + 1) % 3])).second) return false;
            ++count[size_t(T[k])], any[size_t(T[k])] = int(t);
        }
    }
    for (uint64_t h : half)
        if (!half.count(h << 32 | h >> 32)) return false;
    // (round each corner once: the next triangle is the one across the edge from it)
    std::unordered_map<uint64_t, int> next;
    next.reserve(s.tris.size() * 6);
    for (const auto& T : s.tris)
        for (size_t k = 0; k < 3; ++k) next[uint64_t(uint32_t(T[k])) << 32 | uint32_t(T[(k + 1) % 3])] = T[(k + 2) % 3];
    for (size_t v = 0; v < s.verts.size(); ++v) {
        if (any[v] < 0) continue;
        const auto& T = s.tris[size_t(any[v])];
        const int first = T[0] == int(v) ? T[1] : T[1] == int(v) ? T[2] : T[0];
        int w = first, n = 0;
        do w = next[uint64_t(v) << 32 | uint32_t(w)], ++n;
        while (w != first && n <= count[v]);
        if (n != count[v]) return false;
    }
    return !s.tris.empty();
}

bool wrapTriangles(const std::vector<Tri3>& tris, const WrapParams& p, Skin& out, bool* limited) {
    out = Skin();
    std::vector<Tri3> ok;   // (numbers that are none would put it all in one cell)
    std::vector<int> id;
    for (size_t t = 0; t < tris.size(); ++t) {
        double sum = 0;
        for (const Vec3& v : tris[t]) sum += std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z);
        if (sum < 1e12) ok.push_back(tris[t]), id.push_back(int(t));
    }
    if (ok.empty()) return false;
    Wrapper w(ok, p);
    if (limited) *limited = w.limited;
    if (!w.run(out)) return false;
    for (int& f : out.from)
        if (f >= 0) f = id[size_t(f)];
    return true;
}

bool convexSkin(const std::vector<Vec3>& pts, Skin& out) {
    // Quickhull (Barber, Dobkin, Huhdanpaa).
    out = Skin();
    if (pts.size() < 4) return false;
    int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    for (int i = 0; i < int(pts.size()); ++i)
        for (int k = 0; k < 3; ++k) {
            if (pts[size_t(i)][k] < pts[size_t(lo[k])][k]) lo[k] = i;
            if (pts[size_t(i)][k] > pts[size_t(hi[k])][k]) hi[k] = i;
        }
    int ax = 0;
    for (int k = 1; k < 3; ++k)
        if (pts[size_t(hi[k])][k] - pts[size_t(lo[k])][k] > pts[size_t(hi[ax])][ax] - pts[size_t(lo[ax])][ax]) ax = k;
    int a = lo[ax], b = hi[ax], c = -1, d = -1;
    const double size = (pts[size_t(b)] - pts[size_t(a)]).length(), eps = std::max(size * 1e-9, 1e-12);
    if (!(size > kTol)) return false;
    auto P = [&](int i) -> const Vec3& { return pts[size_t(i)]; };
    double best = eps;
    const Vec3 dir = (P(b) - P(a)) / size;
    for (int i = 0; i < int(pts.size()); ++i)
        if (const double l = (P(i) - P(a)).cross(dir).length(); l > best) best = l, c = i;
    if (c < 0) return false;
    const Vec3 n0 = (P(b) - P(a)).cross(P(c) - P(a)).normalized();
    best = std::max(eps, kTol);
    for (int i = 0; i < int(pts.size()); ++i)
        if (const double l = std::fabs((P(i) - P(a)).dot(n0)); l > best) best = l, d = i;
    if (d < 0) return false;
    if ((P(d) - P(a)).dot(n0) > 0) std::swap(b, c);

    struct Side {
        std::array<int, 3> v, next;   // (next[k]: the one across v[k], v[k + 1])
        Vec3 n;
        double off = 0;
        std::vector<int> above;
        int seen = 0;
        bool alive = true;
    };
    std::vector<Side> F;
    auto make = [&](int i, int j, int k) {
        Side s;
        s.v = {i, j, k}, s.next = {-1, -1, -1};
        s.n = (P(j) - P(i)).cross(P(k) - P(i)).normalized();
        s.off = s.n.dot(P(i));
        F.push_back(std::move(s));
        return int(F.size()) - 1;
    };
    make(a, b, c), make(a, d, b), make(b, d, c), make(c, d, a);
    for (Side& s : F)
        for (size_t k = 0; k < 3; ++k)
            for (int o = 0; o < 4; ++o)
                for (size_t q = 0; q < 3; ++q)
                    if (F[size_t(o)].v[q] == s.v[(k + 1) % 3] && F[size_t(o)].v[(q + 1) % 3] == s.v[k]) s.next[k] = o;
    auto give = [&](int p, const std::vector<int>& to) {
        for (int f : to)
            if (F[size_t(f)].n.dot(P(p)) - F[size_t(f)].off > eps) return void(F[size_t(f)].above.push_back(p));
    };
    for (int i = 0; i < int(pts.size()); ++i) give(i, {0, 1, 2, 3});
    std::vector<int> work{0, 1, 2, 3};
    int round = 0;
    struct Rim { int from, to, beyond; };
    while (!work.empty()) {
        const int f = work.back();
        if (!F[size_t(f)].alive || F[size_t(f)].above.empty()) {
            work.pop_back();
            continue;
        }
        int eye = -1;
        double top = -1;
        for (int p : F[size_t(f)].above)
            if (const double h = F[size_t(f)].n.dot(P(p)) - F[size_t(f)].off; h > top) top = h, eye = p;
        // what the point sees goes; new sides from the rim of that to the point
        ++round;
        std::vector<int> gone{f}, orphans;
        std::vector<Rim> rim;
        F[size_t(f)].seen = round;
        for (size_t g = 0; g < gone.size(); ++g)
            for (size_t k = 0; k < 3; ++k) {
                const int o = F[size_t(gone[g])].next[k];
                Side& O = F[size_t(o)];
                if (O.seen == round) continue;
                if (O.n.dot(P(eye)) - O.off > eps) O.seen = round, gone.push_back(o);
                else rim.push_back({F[size_t(gone[g])].v[k], F[size_t(gone[g])].v[(k + 1) % 3], o});
            }
        for (int g : gone) {
            Side& G = F[size_t(g)];
            G.alive = false;
            orphans.insert(orphans.end(), G.above.begin(), G.above.end());
            G.above = {};
        }
        std::unordered_map<int, int> byFrom, byTo;
        std::vector<int> fresh;
        for (const Rim& r : rim) {
            const int s = make(r.from, r.to, eye);
            fresh.push_back(s);
            F[size_t(s)].next[0] = r.beyond;
            Side& O = F[size_t(r.beyond)];
            for (size_t q = 0; q < 3; ++q)
                if (O.v[q] == r.to && O.v[(q + 1) % 3] == r.from) O.next[q] = s;
            if (!byFrom.emplace(r.from, s).second || !byTo.emplace(r.to, s).second) return out = Skin(), false;   // (its numbers too close to tell)
        }
        for (int s : fresh) {
            auto n1 = byFrom.find(F[size_t(s)].v[1]), n2 = byTo.find(F[size_t(s)].v[0]);
            if (n1 == byFrom.end() || n2 == byTo.end()) return out = Skin(), false;
            F[size_t(s)].next[1] = n1->second, F[size_t(s)].next[2] = n2->second;
        }
        for (int p : orphans)
            if (p != eye) give(p, fresh);
        work.insert(work.end(), fresh.begin(), fresh.end());
    }
    std::unordered_map<int, int> to;
    for (const Side& s : F) {
        if (!s.alive) continue;
        std::array<int, 3> T;
        for (size_t k = 0; k < 3; ++k) {
            auto [it, isNew] = to.emplace(s.v[k], int(out.verts.size()));
            if (isNew) out.verts.push_back(P(s.v[k]));
            T[k] = it->second;
        }
        out.tris.push_back(T);
    }
    out.from.assign(out.tris.size(), -1);
    return closedSkin(out);
}

} // namespace animus
