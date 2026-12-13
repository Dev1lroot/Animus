// SPDX-License-Identifier: AGPL-3.0-or-later
#include "TextureMapping.h"
#include "Triangulate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <map>

namespace animus {

UvAffine UvAffine::inverse() const {
    const double D = det();
    if (std::fabs(D) < 1e-300) return {};
    UvAffine r;
    r.a = d / D;
    r.b = -b / D;
    r.c = -c / D;
    r.d = a / D;
    r.e = -(r.a * e + r.b * f);
    r.f = -(r.c * e + r.d * f);
    return r;
}

UvAffine UvAffine::translate(double dx, double dy) {
    UvAffine r;
    r.e = dx;
    r.f = dy;
    return r;
}

UvAffine UvAffine::scaleAbout(const Vec2& c, double sx, double sy) {
    UvAffine r;
    r.a = sx;
    r.d = sy;
    r.e = c.x * (1 - sx);
    r.f = c.y * (1 - sy);
    return r;
}

UvAffine UvAffine::shearAbout(const Vec2& anchor, double k, bool alongU) {
    UvAffine r;
    if (alongU) {
        r.b = k;
        r.e = -k * anchor.y;
    } else {
        r.c = k;
        r.f = -k * anchor.x;
    }
    return r;
}

TexMap explicitTexMap(const Face& f, bool frontSide, const Material* m) {
    const FaceSide& s = frontSide ? f.front : f.back;
    if (s.tex.valid) return s.tex;
    // Mirrors projectedTexCoord: uv = (p . u / w, p . v / h).
    const Vec3 n = s.axis.length2() > 0.5 ? s.axis : (frontSide ? f.normal : -f.normal);
    Vec3 u, v;
    planeBasis(n, u, v);
    double w = 1, h = 1;
    if (m) m->tileSize(w, h);
    TexMap t;
    t.valid = true;
    t.origin = Vec3();
    t.u = u / w;
    t.v = v / h;
    return t;
}

bool moveTexMap(TexMap& map, const UvAffine& moved) {
    if (std::fabs(moved.det()) < 1e-12) return false;
    const UvAffine inv = moved.inverse();
    // uv' = inv(uv) gives new axes and an offset carried by the origin.
    const Vec3 u2 = map.u * inv.a + map.v * inv.b;
    const Vec3 v2 = map.u * inv.c + map.v * inv.d;
    const double uu = u2.dot(u2), uv = u2.dot(v2), vv = v2.dot(v2);
    const double G = uu * vv - uv * uv;
    if (G < 1e-24 * uu * vv || uu <= 0 || vv <= 0) return false;
    // origin - origin' = s, in the span of the axes, with s . u2 = e and s . v2 = f.
    const double alpha = (inv.e * vv - inv.f * uv) / G, beta = (inv.f * uu - inv.e * uv) / G;
    map.origin -= u2 * alpha + v2 * beta;
    map.u = u2;
    map.v = v2;
    map.valid = true;
    for (Vec2& d : map.cornerFix) d = Vec2(inv.a * d.x + inv.b * d.y, inv.c * d.x + inv.d * d.y);
    return true;
}

bool PlaneTexMap::set(const TexMap& map, const Vec3& normal, const Vec3& pointOnPlane) {
    map_ = map;
    on_ = pointOnPlane;
    planeBasis(normal, e1_, e2_);
    m_[0] = e1_.dot(map.u);
    m_[1] = e2_.dot(map.u);
    m_[2] = e1_.dot(map.v);
    m_[3] = e2_.dot(map.v);
    const Vec3 d = on_ - map.origin;
    t_[0] = d.dot(map.u);
    t_[1] = d.dot(map.v);
    return std::fabs(m_[0] * m_[3] - m_[1] * m_[2]) > 1e-12;
}

Vec2 PlaneTexMap::uvAt(const Vec3& p) const {
    const Vec3 d = p - map_.origin;
    return {d.dot(map_.u), d.dot(map_.v)};
}

Vec3 PlaneTexMap::pointAt(const Vec2& uv) const {
    const double D = m_[0] * m_[3] - m_[1] * m_[2];
    const double a = uv.x - t_[0], b = uv.y - t_[1];
    const double x = (m_[3] * a - m_[1] * b) / D, y = (m_[0] * b - m_[2] * a) / D;
    return on_ + e1_ * x + e2_ * y;
}

UvAffine PlaneTexMap::rotationAbout(const Vec2& c, double angle) const {
    // M R M^-1, with M the plane -> uv part: a turn in the world, whatever the
    // texture's proportions, stretch or skew.
    const double D = m_[0] * m_[3] - m_[1] * m_[2];
    const double co = std::cos(angle), si = std::sin(angle);
    const double i0 = m_[3] / D, i1 = -m_[1] / D, i2 = -m_[2] / D, i3 = m_[0] / D;
    const double r0 = co * i0 - si * i2, r1 = co * i1 - si * i3, r2 = si * i0 + co * i2, r3 = si * i1 + co * i3;
    UvAffine t;
    t.a = m_[0] * r0 + m_[1] * r2;
    t.b = m_[0] * r1 + m_[1] * r3;
    t.c = m_[2] * r0 + m_[3] * r2;
    t.d = m_[2] * r1 + m_[3] * r3;
    t.e = c.x - (t.a * c.x + t.b * c.y);
    t.f = c.y - (t.c * c.x + t.d * c.y);
    return t;
}

double PlaneTexMap::angleOf(const Vec2& c, const Vec3& p) const {
    const Vec3 d = p - pointAt(c);
    return std::atan2(d.dot(e2_), d.dot(e1_));
}

double PlaneTexMap::lengthU() const { return (pointAt(Vec2(1, 0)) - pointAt(Vec2(0, 0))).length(); }
double PlaneTexMap::lengthV() const { return (pointAt(Vec2(0, 1)) - pointAt(Vec2(0, 0))).length(); }

// ---------------------------------------------------------------------------
// Shared UV map
// ---------------------------------------------------------------------------

namespace {

// The origin for axes u, v under which point a has texture coordinates uvA.
Vec3 originFor(const Vec3& a, const Vec2& uvA, const Vec3& u, const Vec3& v) {
    const double uu = u.dot(u), uv = u.dot(v), vv = v.dot(v), G = uu * vv - uv * uv;
    if (std::fabs(G) < 1e-300) return a;
    const double al = (uvA.x * vv - uvA.y * uv) / G, be = (uvA.y * uu - uvA.x * uv) / G;
    return a - (u * al + v * be);
}

Vec2 uvOf(const TexMap& t, const Vec3& p) {
    const Vec3 d = p - t.origin;
    return {d.dot(t.u), d.dot(t.v)};
}

// The direction from edge (a, b) into face f, in its plane (zero if it can't be told).
Vec3 inward(const Mesh& m, Id f, const Vec3& a, const Vec3& b) {
    const Vec3 e = (b - a).normalized();
    Vec3 w = m.faces[f].normal.cross(e);
    if (w.length2() < 1e-24) return Vec3();
    w = w.normalized();
    const Vec3 mid = (a + b) * 0.5;
    for (double eps : {1e-4, 1e-3, 1e-2}) {
        const double d = eps * std::max((b - a).length(), 1e-6);
        const bool plus = m.pointInFace(f, mid + w * d, false), minus = m.pointInFace(f, mid - w * d, false);
        if (plus != minus) return plus ? w : -w;
    }
    return (m.faceInteriorPoint(f) - mid).dot(w) >= 0 ? w : -w;
}

// g's map: f's map with g turned flat about their edge (a, b), onto the far side of it from f.
bool unfoldAcross(const Mesh& m, Id f, Id g, const Vec3& a, const Vec3& b, const TexMap& mf, TexMap& mg) {
    if ((b - a).length2() < 1e-24) return false;
    const Vec3 e = (b - a).normalized();
    const Vec3 wf = inward(m, f, a, b), wg = inward(m, g, a, b);
    if (wf.length2() < 0.5 || wg.length2() < 0.5) return false;
    // R: e -> e, wg -> -wf, e x wg -> e x -wf. Its transpose takes f's axes over to g.
    const Vec3 c0 = e, c1 = -wf, c2 = e.cross(-wf);
    const Vec3 r0 = e, r1 = wg, r2 = e.cross(wg);
    auto back = [&](const Vec3& x) { return r0 * c0.dot(x) + r1 * c1.dot(x) + r2 * c2.dot(x); };
    mg = mf;
    mg.u = back(mf.u);
    mg.v = back(mf.v);
    mg.origin = originFor(a, uvOf(mf, a), mg.u, mg.v);
    mg.valid = true;
    return true;
}

void applyLinear(TexMap& t, double a, double b, double c, double d) {
    // uv' = [a b; c d] uv, uv = (p - origin) . (u, v)
    const Vec3 u = t.u * a + t.v * b, v = t.u * c + t.v * d;
    t.u = u;
    t.v = v;
}

} // namespace

namespace {

// The texture's frame turned in 3D: U (right), V (up), W (the way it looks).
void textureFrame(const Vec3& degrees, Vec3& U, Vec3& V, Vec3& W) {
    const Mat4 R = Mat4::rotation(Vec3(0, 0, 1), degrees.z * kPi / 180) * Mat4::rotation(Vec3(0, 1, 0), degrees.y * kPi / 180) *
                   Mat4::rotation(Vec3(1, 0, 0), degrees.x * kPi / 180);
    U = R.transformDir(Vec3(1, 0, 0)).normalized();
    V = R.transformDir(Vec3(0, 0, 1)).normalized();
    W = R.transformDir(Vec3(0, 1, 0)).normalized();
}

// The side whose material shows a texture (the front if neither or both).
bool texturedSide(const Face& F, const std::vector<Material>& mats) {
    auto tex = [&](Id id) { return id >= 0 && id < (Id)mats.size() && mats[id].hasTexture(); };
    return tex(F.front.material) || !tex(F.back.material);
}

// Sparse symmetric system, solved by conjugate gradients (Jacobi preconditioned).
struct LeastSquares {
    int n = 0;
    std::vector<std::map<int, double>> AtA;
    std::vector<double> Atb;
    explicit LeastSquares(int size) : n(size), AtA(size), Atb(size, 0.0) {}
    // One equation sum(c_k x_k) = rhs, weight w (its square counts).
    void row(const std::vector<std::pair<int, double>>& terms, double rhs, double w) {
        for (const auto& [i, ci] : terms) {
            if (i < 0) continue;
            Atb[i] += w * ci * rhs;
            for (const auto& [j, cj] : terms)
                if (j >= 0) AtA[i][j] += w * ci * cj;
        }
    }
    bool solve(std::vector<double>& x, int maxIter = 20000) const {
        std::vector<std::vector<std::pair<int, double>>> rows(n);
        std::vector<double> diag(n, 1.0);
        for (int i = 0; i < n; ++i) {
            rows[i].assign(AtA[i].begin(), AtA[i].end());
            auto d = AtA[i].find(i);
            if (d != AtA[i].end() && d->second > 0) diag[i] = d->second;
        }
        auto mul = [&](const std::vector<double>& v, std::vector<double>& out) {
            for (int i = 0; i < n; ++i) {
                double s = 0;
                for (const auto& [j, c] : rows[i]) s += c * v[j];
                out[i] = s;
            }
        };
        std::vector<double> r(n), z(n), p(n), q(n);
        mul(x, q);
        double bn = 0;
        for (int i = 0; i < n; ++i) r[i] = Atb[i] - q[i], bn += Atb[i] * Atb[i];
        bn = std::sqrt(std::max(bn, 1e-300));
        for (int i = 0; i < n; ++i) z[i] = r[i] / diag[i], p[i] = z[i];
        double rz = 0;
        for (int i = 0; i < n; ++i) rz += r[i] * z[i];
        for (int it = 0; it < maxIter; ++it) {
            double rn = 0;
            for (double v : r) rn += v * v;
            if (std::sqrt(rn) <= 1e-13 * bn) return true;
            mul(p, q);
            double pq = 0;
            for (int i = 0; i < n; ++i) pq += p[i] * q[i];
            if (std::fabs(pq) < 1e-300) return true;
            const double al = rz / pq;
            for (int i = 0; i < n; ++i) x[i] += al * p[i], r[i] -= al * q[i];
            for (int i = 0; i < n; ++i) z[i] = r[i] / diag[i];
            double rz2 = 0;
            for (int i = 0; i < n; ++i) rz2 += r[i] * z[i];
            const double be = rz2 / rz;
            rz = rz2;
            for (int i = 0; i < n; ++i) p[i] = z[i] + be * p[i];
        }
        return false;
    }
};

// A face's corners, loop by loop (outer, then holes).
std::vector<std::vector<Id>> cornerLoopsOf(const Face& F) {
    std::vector<std::vector<Id>> L{F.outer};
    for (const auto& h : F.holes) L.push_back(h);
    return L;
}

// The texture coordinates of every corner of the piece's faces, solved together: one value for a vertex on every
// face around it (but across the seams where it closes round, where the faces differ by their shift), each
// triangle of each face as little stretched or skewed as that lets it be (least squares conformal). The root's
// corners stay where its map puts them. In metres; corners[f] in the order of cornerLoopsOf.
void solveCorners(const Mesh& m, Id root, const std::map<Id, TexMap>& maps, const std::vector<std::tuple<Id, Id, Id, Vec2, bool>>& joins,
                  std::map<Id, std::vector<Vec2>>& corners) {
    // Corners as (face, vertex) -> one unknown per group of corners joined across edges.
    std::map<std::pair<Id, Id>, int> cornerId;
    std::vector<std::pair<Id, Id>> cornerKey;
    for (const auto& [f, t] : maps)
        for (const auto& L : cornerLoopsOf(m.faces[f]))
            for (Id v : L)
                if (!cornerId.count({f, v})) cornerId[{f, v}] = (int)cornerKey.size(), cornerKey.push_back({f, v});
    std::vector<int> parent(cornerKey.size());
    for (size_t i = 0; i < parent.size(); ++i) parent[i] = (int)i;
    std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
    for (const auto& [e, f, g, off, seam] : joins) {
        if (seam) continue;
        for (Id v : m.edges[e].v) {
            auto a = cornerId.find({f, v}), b = cornerId.find({g, v});
            if (a != cornerId.end() && b != cornerId.end()) parent[find(a->second)] = find(b->second);
        }
    }
    // Groups holding a corner of the root are fixed there.
    std::map<int, int> unknown;
    std::map<int, Vec2> fixed;
    for (size_t i = 0; i < cornerKey.size(); ++i)
        if (cornerKey[i].first == root) fixed[find((int)i)] = uvOf(maps.at(root), m.pos(cornerKey[i].second));
    std::vector<double> x;
    for (size_t i = 0; i < cornerKey.size(); ++i) {
        const int g = find((int)i);
        if (fixed.count(g) || unknown.count(g)) continue;
        unknown[g] = (int)x.size() / 2;
        const Vec2 start = uvOf(maps.at(cornerKey[i].first), m.pos(cornerKey[i].second));
        x.push_back(start.x);
        x.push_back(start.y);
    }
    auto groupOf = [&](Id f, Id v) { return find(cornerId.at({f, v})); };
    if (!x.empty()) {
        LeastSquares ls((int)x.size());
        // A term of corner (f, v) in component c (0: u, 1: v), times k: an unknown, or a known value moved over.
        struct Terms {
            std::vector<std::pair<int, double>> t;
            double rhs = 0;
        };
        auto add = [&](Terms& T, int g, int c, double k) {
            auto fx = fixed.find(g);
            if (fx != fixed.end()) T.rhs -= k * (c == 0 ? fx->second.x : fx->second.y);
            else T.t.push_back({2 * unknown.at(g) + c, k});
        };
        double meanArea = 0;
        int nTris = 0;
        struct Tri { int g[3]; Vec2 q[3]; double area; };
        std::vector<Tri> tris;
        for (const auto& [f, t] : maps) {
            if (f == root) continue;
            const Face& F = m.faces[f];
            // The face's plane, turned the way its unfolded map turns (so conformal means not mirrored either).
            Vec3 e1, e2;
            planeBasis(F.normal, e1, e2);
            if (e1.dot(t.u) * e2.dot(t.v) - e2.dot(t.u) * e1.dot(t.v) < 0) e2 = -e2;
            const Vec3 o = m.pos(F.outer[0]);
            std::vector<std::vector<Vec2>> loops2;
            std::vector<Id> flat;
            for (const auto& L : cornerLoopsOf(F)) {
                loops2.emplace_back();
                for (Id v : L) {
                    const Vec3 d = m.pos(v) - o;
                    loops2.back().push_back(Vec2(d.dot(e1), d.dot(e2)));
                    flat.push_back(v);
                }
            }
            std::vector<Vec2> pts;
            for (const auto& L : loops2) pts.insert(pts.end(), L.begin(), L.end());
            for (const auto& tri : triangulatePolygon(loops2)) {
                Tri T;
                for (int k = 0; k < 3; ++k) T.g[k] = groupOf(f, flat[tri[k]]), T.q[k] = pts[tri[k]];
                T.area = 0.5 * (T.q[1] - T.q[0]).cross(T.q[2] - T.q[0]);
                if (std::fabs(T.area) < 1e-14) continue;
                tris.push_back(T);
                meanArea += std::fabs(T.area);
                ++nTris;
            }
        }
        meanArea = nTris ? meanArea / nTris : 1;
        for (const Tri& T : tris) {
            // Gradient of a linear function over the triangle: sum f_k g_k, g_k = perp(q_{k+2} - q_{k+1}) / 2A.
            Vec2 g[3];
            for (int k = 0; k < 3; ++k) {
                const Vec2 d = T.q[(k + 2) % 3] - T.q[(k + 1) % 3];
                g[k] = Vec2(-d.y, d.x) * (1 / (2 * T.area));
            }
            const double w = std::fabs(T.area) / meanArea;
            // du/dx - dv/dy = 0 and du/dy + dv/dx = 0.
            Terms r1, r2;
            for (int k = 0; k < 3; ++k) {
                add(r1, T.g[k], 0, g[k].x);
                add(r1, T.g[k], 1, -g[k].y);
                add(r2, T.g[k], 0, g[k].y);
                add(r2, T.g[k], 1, g[k].x);
            }
            if (!r1.t.empty()) ls.row(r1.t, r1.rhs, w);
            if (!r2.t.empty()) ls.row(r2.t, r2.rhs, w);
        }
        // Across a seam: the same corner of both faces, shifted by the seam's whole move.
        for (const auto& [e, f, g, off, seam] : joins) {
            if (!seam) continue;
            for (Id v : m.edges[e].v)
                for (int c = 0; c < 2; ++c) {
                    Terms r;
                    r.rhs = c == 0 ? off.x : off.y;
                    add(r, groupOf(g, v), c, 1);
                    add(r, groupOf(f, v), c, -1);
                    if (!r.t.empty()) ls.row(r.t, r.rhs, 1e4);
                }
        }
        // Held a little where unfolding put it (so nothing is left free).
        for (size_t i = 0; i < x.size(); ++i) ls.row({{(int)i, 1}}, x[i], 1e-6);
        ls.solve(x);
    }
    for (const auto& [f, t] : maps) {
        std::vector<Vec2>& out = corners[f];
        for (const auto& L : cornerLoopsOf(m.faces[f]))
            for (Id v : L) {
                const int g = groupOf(f, v);
                auto fx = fixed.find(g);
                out.push_back(fx != fixed.end() ? fx->second : Vec2(x[2 * unknown.at(g)], x[2 * unknown.at(g) + 1]));
            }
    }
}

// The face's map from its corners' texture coordinates: the plane map closest to them, and what is left over at
// each corner (nothing left over: no corners kept).
TexMap mapFromCorners(const Mesh& m, Id f, const std::vector<Vec2>& uv) {
    const Face& F = m.faces[f];
    std::vector<Vec3> pos;
    std::vector<int> loops;
    for (const auto& L : cornerLoopsOf(F)) {
        loops.push_back((int)L.size());
        for (Id v : L) pos.push_back(m.pos(v));
    }
    Vec3 e1, e2;
    planeBasis(F.normal, e1, e2);
    const Vec3 o = pos[0];
    // Least squares: uv = A q + t over the corners.
    double S[3][3] = {}, Bu[3] = {}, Bv[3] = {};
    for (size_t k = 0; k < pos.size(); ++k) {
        const Vec3 d = pos[k] - o;
        const double r[3] = {d.dot(e1), d.dot(e2), 1};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) S[i][j] += r[i] * r[j];
            Bu[i] += r[i] * uv[k].x;
            Bv[i] += r[i] * uv[k].y;
        }
    }
    auto solve3 = [&](const double B[3], double out[3]) {
        const double D = S[0][0] * (S[1][1] * S[2][2] - S[1][2] * S[2][1]) - S[0][1] * (S[1][0] * S[2][2] - S[1][2] * S[2][0]) +
                         S[0][2] * (S[1][0] * S[2][1] - S[1][1] * S[2][0]);
        if (std::fabs(D) < 1e-300) return false;
        for (int c = 0; c < 3; ++c) {
            double M[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) M[i][j] = j == c ? B[i] : S[i][j];
            out[c] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                      M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / D;
        }
        return true;
    };
    double cu[3], cv[3];
    TexMap t;
    if (!solve3(Bu, cu) || !solve3(Bv, cv)) return t;
    t.valid = true;
    t.u = e1 * cu[0] + e2 * cu[1];
    t.v = e1 * cv[0] + e2 * cv[1];
    t.origin = originFor(o, Vec2(cu[2], cv[2]), t.u, t.v);
    double worst = 0;
    std::vector<Vec2> fix(pos.size());
    for (size_t k = 0; k < pos.size(); ++k) {
        fix[k] = uv[k] - uvOf(t, pos[k]);
        worst = std::max(worst, fix[k].length());
    }
    if (worst > 1e-9) {
        t.cornerPos = pos;
        t.cornerFix = fix;
        t.cornerLoops = loops;
    }
    return t;
}

} // namespace

SharedUvResult mapTexture(Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials, const TextureProjection& opt) {
    SharedUvResult res;
    std::set<Id> todo;
    for (Id f : faces)
        if (f >= 0 && f < (Id)m.faces.size() && m.faces[f].alive) todo.insert(f);
    auto mat = [&](Id id) -> const Material* { return id >= 0 && id < (Id)materials.size() ? &materials[id] : nullptr; };
    Vec3 U, V, W;
    textureFrame(opt.rotationDegrees, U, V, W);
    const double scale = opt.scale > 1e-9 ? opt.scale : 1;

    if (opt.mode != TextureProjection::Surface) {
        // Projected from the turned frame: along W for all (planar), or each face along the axis it faces most (box).
        for (Id f : todo) {
            Face& F = m.faces[f];
            const bool side = texturedSide(F, materials);
            const Material* fm = mat(side ? F.front.material : F.back.material);
            double tw = 1, th = 1;
            if (fm) fm->tileSize(tw, th);
            tw *= scale, th *= scale;
            Vec3 right = U, up = V;
            if (opt.mode == TextureProjection::Box) {
                const Vec3 n = side ? F.normal : -F.normal;
                const double du = std::fabs(n.dot(U)), dv = std::fabs(n.dot(V)), dw = std::fabs(n.dot(W));
                const Vec3 A = du >= dv && du >= dw ? U * (n.dot(U) >= 0 ? 1 : -1) : dv >= dw ? V * (n.dot(V) >= 0 ? 1 : -1) : W * (n.dot(W) >= 0 ? 1 : -1);
                up = dv >= du && dv >= dw ? W * (n.dot(V) >= 0 ? -1 : 1) : V;
                right = up.cross(A).normalized();
            }
            TexMap t;
            t.valid = true;
            t.projected = true;
            t.u = right / tw;
            t.v = up / th;
            F.front.tex = F.back.tex = t;
            ++res.faces;
        }
        res.surfaces = res.faces ? 1 : 0;
        m.touch();
        return res;
    }

    while (!todo.empty()) {
        // One connected piece at a time.
        std::set<Id> piece;
        {
            std::vector<Id> st{*todo.begin()};
            while (!st.empty()) {
                const Id f = st.back();
                st.pop_back();
                if (!todo.count(f) || !piece.insert(f).second) continue;
                for (Id e : m.faceEdges(f))
                    for (Id g : m.edgeFaces(e))
                        if (todo.count(g) && !piece.count(g)) st.push_back(g);
            }
        }
        for (Id f : piece) todo.erase(f);
        // From the first face (keeping its mapping), or the largest (the texture upright in the frame).
        Id root = *piece.begin();
        if (!opt.keepFirst)
            for (Id f : piece)
                if (m.faceArea(f) > m.faceArea(root) + 1e-12) root = f;
        const Face& R = m.faces[root];
        const bool side = texturedSide(R, materials);
        const Material* rm = mat(side ? R.front.material : R.back.material);
        double tw = 1, th = 1;
        if (rm) rm->tileSize(tw, th);
        if (!opt.keepFirst) tw *= scale, th *= scale;
        // In metres first (tiles taken out), so turning and relaxing it is true to shape.
        TexMap start;
        if (opt.keepFirst) {
            start = explicitTexMap(R, side, rm);
            start.u = start.u * tw;
            start.v = start.v * th;
        } else {
            const Vec3 n = side ? R.normal : -R.normal;
            Vec3 up = V - n * n.dot(V);
            if (up.length() < 0.2) up = W - n * n.dot(W);
            up = up.normalized();
            start.valid = true;
            start.origin = Vec3();
            start.v = up;
            start.u = up.cross(n).normalized();
        }
        // Unfolded across the edges, from the root.
        std::map<Id, TexMap> maps{{root, start}};
        std::set<Id> treeEdges;
        std::deque<Id> queue{root};
        std::set<Id> left = piece;
        left.erase(root);
        while (!queue.empty()) {
            const Id f = queue.front();
            queue.pop_front();
            for (Id e : m.faceEdges(f)) {
                const Vec3 a = m.pos(m.edges[e].v[0]), b = m.pos(m.edges[e].v[1]);
                for (Id g : m.edgeFaces(e)) {
                    if (g == f || !left.count(g)) continue;
                    TexMap mg;
                    if (!unfoldAcross(m, f, g, a, b, maps[f], mg)) continue;
                    maps[g] = mg;
                    treeEdges.insert(e);
                    left.erase(g);
                    queue.push_back(g);
                }
            }
        }
        // How many ways round it closes: 1 - Euler characteristic (0 for a piece like a disc, 1 for a band).
        std::set<Id> pv, pe;
        int pf = 0;
        for (const auto& [f, t] : maps) {
            pf += 1 - (int)m.faces[f].holes.size();
            for (Id e : m.faceEdges(f)) {
                pe.insert(e);
                for (Id v : m.edges[e].v) pv.insert(v);
            }
        }
        const int loops = std::max(0, 1 - ((int)pv.size() - (int)pe.size() + pf));
        // Every other edge two faces share: joined, or (where it closes round) a seam the texture jumps across.
        struct Join { Id e, f, g; Vec2 da, db; };
        std::vector<Join> others;
        for (const auto& [f, mf] : maps)
            for (Id e : m.faceEdges(f)) {
                if (treeEdges.count(e)) continue;
                const Vec3 a = m.pos(m.edges[e].v[0]), b = m.pos(m.edges[e].v[1]);
                for (Id g : m.edgeFaces(e)) {
                    if (g <= f || !maps.count(g)) continue;
                    const TexMap& mg = maps.at(g);
                    others.push_back({e, f, g, uvOf(mg, a) - uvOf(mf, a), uvOf(mg, b) - uvOf(mf, b)});
                }
            }
        std::vector<std::pair<Vec2, int>> jumps;
        std::vector<int> jumpOf(others.size(), -1);
        if (loops > 0) {
            for (size_t k = 0; k < others.size(); ++k) {
                const Vec2 da = others[k].da, db = others[k].db;
                const double len = da.length();
                if (len < 1e-6 || (da - db).length() > 0.02 * len) continue; // not a plain shift
                Vec2 d = da;
                if (d.x < -1e-9 || (std::fabs(d.x) <= 1e-9 && d.y < 0)) d = d * -1.0;
                int found = -1;
                for (size_t j = 0; j < jumps.size(); ++j)
                    if ((jumps[j].first - d).length() < 0.02 * (1 + len)) found = (int)j;
                if (found < 0) jumps.push_back({d, 0}), found = (int)jumps.size() - 1;
                ++jumps[found].second;
                jumpOf[k] = found;
            }
            // The commonest shifts, as many as the ways it closes round (and different ways).
            std::vector<int> byCount(jumps.size());
            for (size_t j = 0; j < jumps.size(); ++j) byCount[j] = (int)j;
            std::sort(byCount.begin(), byCount.end(), [&](int x, int y) { return jumps[x].second > jumps[y].second; });
            std::vector<int> kept;
            for (int j : byCount) {
                if ((int)kept.size() >= loops) break;
                bool parallel = false;
                for (int k : kept) parallel |= std::fabs(jumps[j].first.cross(jumps[k].first)) < 1e-3 * jumps[j].first.length() * jumps[k].first.length();
                if (!parallel) kept.push_back(j);
            }
            std::vector<std::pair<Vec2, int>> keptJumps;
            std::map<int, int> remap;
            for (int j : kept) remap[j] = (int)keptJumps.size(), keptJumps.push_back(jumps[j]);
            for (int& j : jumpOf) j = remap.count(j) ? remap[j] : -1;
            jumps = keptJumps;
        }
        // Joined along every edge but the seams (those keep their shift): where unfolding left breaks (curves that
        // do not unfold flat), the texture of every corner solved together.
        bool needsRelax = false;
        std::vector<std::tuple<Id, Id, Id, Vec2, bool>> joins;
        for (const auto& [f, mf] : maps)
            for (Id e : m.faceEdges(f))
                if (treeEdges.count(e))
                    for (Id g : m.edgeFaces(e))
                        if (g > f && maps.count(g)) joins.push_back({e, f, g, Vec2(), false});
        for (size_t k = 0; k < others.size(); ++k) {
            const Join& j = others[k];
            Vec2 off;
            if (jumpOf[k] >= 0) off = (j.da + j.db) * 0.5;
            else needsRelax |= std::max(j.da.length(), j.db.length()) > 1e-7;
            joins.push_back({j.e, j.f, j.g, off, jumpOf[k] >= 0});
        }
        std::map<Id, std::vector<Vec2>> corners;
        if (needsRelax) solveCorners(m, root, maps, joins, corners);
        // Metres -> tiles; turned to run round and stretched to whole tiles where it closes round.
        double A[4] = {1 / tw, 0, 0, 1 / th};
        if (!jumps.empty()) {
            const Vec2 d1 = jumps[0].first;
            const double L = d1.length();
            const double c = d1.x / L, s = d1.y / L;
            const int n = std::max(1, (int)std::lround(L / tw));
            const double w2 = L / n;
            A[0] = c / w2, A[1] = s / w2, A[2] = -s / th, A[3] = c / th;
            res.tilesAround = n;
            for (size_t k = 1; k < jumps.size(); ++k) {
                const Vec2 q = jumps[k].first;
                const Vec2 t1(A[0] * d1.x + A[1] * d1.y, A[2] * d1.x + A[3] * d1.y);
                const Vec2 t2(A[0] * q.x + A[1] * q.y, A[2] * q.x + A[3] * q.y);
                const double D = t1.x * t2.y - t1.y * t2.x;
                if (std::fabs(D) < 1e-6 * t1.length() * t2.length()) continue;
                Vec2 r2(std::round(t2.x), std::round(t2.y));
                if (std::fabs(r2.y) < 0.5) r2.y = t2.y >= 0 ? 1 : -1;
                const double i00 = t2.y / D, i01 = -t2.x / D, i10 = -t1.y / D, i11 = t1.x / D;
                const double B[4] = {t1.x * i00 + r2.x * i10, t1.x * i01 + r2.x * i11, t1.y * i00 + r2.y * i10, t1.y * i01 + r2.y * i11};
                const double N[4] = {B[0] * A[0] + B[1] * A[2], B[0] * A[1] + B[1] * A[3], B[2] * A[0] + B[3] * A[2], B[2] * A[1] + B[3] * A[3]};
                std::copy(N, N + 4, A);
                res.tilesAround2 = (int)std::lround(std::fabs(r2.y));
                break;
            }
        }
        for (auto& [f, t] : maps) {
            if (corners.count(f)) {
                std::vector<Vec2>& c = corners[f];
                for (Vec2& q : c) q = Vec2(A[0] * q.x + A[1] * q.y, A[2] * q.x + A[3] * q.y);
                const TexMap fitted = mapFromCorners(m, f, c);
                if (fitted.valid) t = fitted;
                else applyLinear(t, A[0], A[1], A[2], A[3]);
            } else
                applyLinear(t, A[0], A[1], A[2], A[3]);
            t.shared = true;
            t.projected = false;
            m.faces[f].front.tex = t;
            m.faces[f].back.tex = t;
            ++res.faces;
        }
        ++res.surfaces;
    }
    m.touch();
    return res;
}

SharedUvResult shareTextureMap(Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials) {
    TextureProjection opt;
    opt.keepFirst = true;
    return mapTexture(m, faces, materials, opt);
}

double textureSeamGap(const Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials, double* worstStretch) {
    double gap = 0, stretch = 1;
    auto mat = [&](Id id) -> const Material* { return id >= 0 && id < (Id)materials.size() ? &materials[id] : nullptr; };
    for (Id f : faces) {
        if (f < 0 || f >= (Id)m.faces.size() || !m.faces[f].alive) continue;
        const Face& F = m.faces[f];
        const bool sf = texturedSide(F, materials);
        const Material* mf = mat(sf ? F.front.material : F.back.material);
        for (Id e : m.faceEdges(f))
            for (Id g : m.edgeFaces(e)) {
                if (g <= f || !faces.count(g) || !m.faces[g].alive) continue;
                const Face& G = m.faces[g];
                const bool sg = texturedSide(G, materials);
                const Material* mg = mat(sg ? G.front.material : G.back.material);
                for (Id v : m.edges[e].v) {
                    const Vec2 d = faceTexCoord(F, sf, m.pos(v), mf) - faceTexCoord(G, sg, m.pos(v), mg);
                    gap = std::max(gap, std::hypot(d.x - std::round(d.x), d.y - std::round(d.y)));
                }
            }
        if (worstStretch) {
            // How much the texture is stretched one way more than the other, triangle by triangle of the face.
            Vec3 e1, e2;
            planeBasis(F.normal, e1, e2);
            double tw = 1, th = 1;
            if (mf) mf->tileSize(tw, th);
            std::vector<std::vector<Vec2>> loops;
            std::vector<Vec3> pts;
            for (const auto& L : cornerLoopsOf(F)) {
                loops.emplace_back();
                for (Id v : L) {
                    const Vec3 d = m.pos(v) - m.pos(F.outer[0]);
                    loops.back().push_back(Vec2(d.dot(e1), d.dot(e2)));
                    pts.push_back(m.pos(v));
                }
            }
            std::vector<Vec2> q;
            for (const auto& L : loops) q.insert(q.end(), L.begin(), L.end());
            for (const auto& tri : triangulatePolygon(loops)) {
                const Vec2 q0 = q[tri[0]], q1 = q[tri[1]], q2 = q[tri[2]];
                const double D = (q1 - q0).cross(q2 - q0);
                if (std::fabs(D) < 1e-14) continue;
                Vec2 uv[3];
                for (int k = 0; k < 3; ++k) {
                    uv[k] = faceTexCoord(F, sf, pts[tri[k]], mf);
                    uv[k] = Vec2(uv[k].x * tw, uv[k].y * th);
                }
                // J = [duv1 duv2] [dq1 dq2]^-1
                const Vec2 a1 = q1 - q0, a2 = q2 - q0, b1 = uv[1] - uv[0], b2 = uv[2] - uv[0];
                const double i00 = a2.y / D, i01 = -a2.x / D, i10 = -a1.y / D, i11 = a1.x / D;
                const double a = b1.x * i00 + b2.x * i10, b = b1.x * i01 + b2.x * i11, c = b1.y * i00 + b2.y * i10, d = b1.y * i01 + b2.y * i11;
                const double s1 = a * a + b * b + c * c + d * d, det = std::fabs(a * d - b * c);
                const double disc = std::sqrt(std::max(0.0, s1 * s1 / 4 - det * det));
                const double big = std::sqrt(s1 / 2 + disc), small = std::sqrt(std::max(1e-300, s1 / 2 - disc));
                stretch = std::max(stretch, big / small);
            }
        }
    }
    if (worstStretch) *worstStretch = stretch;
    return gap;
}

void retileSide(FaceSide& s, const Material* from, const Material* to) {
    if (!s.tex.valid) return;
    if (!s.tex.shared && !s.tex.projected) {
        s.tex.valid = false;
        return;
    }
    double w0 = 1, h0 = 1, w1 = 1, h1 = 1;
    if (from) from->tileSize(w0, h0);
    if (to) to->tileSize(w1, h1);
    s.tex.u = s.tex.u * (w0 / w1);
    s.tex.v = s.tex.v * (h0 / h1);
    for (Vec2& d : s.tex.cornerFix) d = Vec2(d.x * (w0 / w1), d.y * (h0 / h1));
}

} // namespace animus
