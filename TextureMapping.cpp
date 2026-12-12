// SPDX-License-Identifier: AGPL-3.0-or-later
#include "TextureMapping.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>

namespace forma {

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

SharedUvResult shareTextureMap(Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials) {
    SharedUvResult res;
    std::set<Id> todo;
    for (Id f : faces)
        if (f >= 0 && f < (Id)m.faces.size() && m.faces[f].alive) todo.insert(f);
    auto mat = [&](Id id) -> const Material* { return id >= 0 && id < (Id)materials.size() ? &materials[id] : nullptr; };
    while (!todo.empty()) {
        // One connected piece at a time, from its first face.
        const Id root = *todo.begin();
        const Face& R = m.faces[root];
        const bool side = mat(R.front.material) && mat(R.front.material)->hasTexture() ? true
                          : mat(R.back.material) && mat(R.back.material)->hasTexture() ? false
                                                                                         : true;
        const Material* rm = mat(side ? R.front.material : R.back.material);
        double tw = 1, th = 1;
        if (rm) rm->tileSize(tw, th);
        // Unfolded in metres first (the root's own map with its tiles taken out), so turning it is true to shape.
        TexMap start = explicitTexMap(R, side, rm);
        start.u = start.u * tw;
        start.v = start.v * th;
        std::map<Id, TexMap> maps{{root, start}};
        std::set<Id> treeEdges;
        std::deque<Id> queue{root};
        todo.erase(root);
        while (!queue.empty()) {
            const Id f = queue.front();
            queue.pop_front();
            for (Id e : m.faceEdges(f)) {
                const Vec3 a = m.pos(m.edges[e].v[0]), b = m.pos(m.edges[e].v[1]);
                for (Id g : m.edgeFaces(e)) {
                    if (g == f || !todo.count(g)) continue;
                    TexMap mg;
                    if (!unfoldAcross(m, f, g, a, b, maps[f], mg)) continue;
                    maps[g] = mg;
                    treeEdges.insert(e);
                    todo.erase(g);
                    queue.push_back(g);
                }
            }
        }
        // Where it meets itself: by how much the texture is moved there (the same all along a seam of a band).
        std::vector<std::pair<Vec2, int>> jumps;
        for (const auto& [f, mf] : maps)
            for (Id e : m.faceEdges(f)) {
                if (treeEdges.count(e)) continue;
                const Vec3 a = m.pos(m.edges[e].v[0]), b = m.pos(m.edges[e].v[1]);
                for (Id g : m.edgeFaces(e)) {
                    if (g <= f || !maps.count(g)) continue;
                    const TexMap& mg = maps.at(g);
                    const Vec2 da = uvOf(mg, a) - uvOf(mf, a), db = uvOf(mg, b) - uvOf(mf, b);
                    const double len = da.length();
                    if (len < 1e-6 || (da - db).length() > 1e-5 * (1 + len)) continue; // joined, or not a plain shift
                    // (the same shift either way round counts once)
                    Vec2 d = da;
                    if (d.x < -1e-9 || (std::fabs(d.x) <= 1e-9 && d.y < 0)) d = d * -1.0;
                    bool found = false;
                    for (auto& [j, n] : jumps)
                        if ((j - d).length() < 1e-4 * (1 + len)) found = true, ++n;
                    if (!found) jumps.push_back({d, 1});
                }
            }
        std::sort(jumps.begin(), jumps.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
        // The final map: metres -> tiles, turned and stretched where it closes around.
        double A[4] = {1 / tw, 0, 0, 1 / th};
        if (!jumps.empty()) {
            const Vec2 d1 = jumps[0].first;
            const double L = d1.length();
            const double c = d1.x / L, s = d1.y / L; // turn d1 onto +u
            const int n = std::max(1, (int)std::lround(L / tw));
            const double w2 = L / n; // the tile width that fits n times around
            // [1/w2 0; 0 1/th] * [c s; -s c]
            A[0] = c / w2, A[1] = s / w2, A[2] = -s / th, A[3] = c / th;
            res.tilesAround = n;
            // A second way around (a torus): that shift made whole tiles too, the first kept.
            for (size_t k = 1; k < jumps.size(); ++k) {
                const Vec2 q = jumps[k].first;
                const Vec2 t1(A[0] * d1.x + A[1] * d1.y, A[2] * d1.x + A[3] * d1.y);
                const Vec2 t2(A[0] * q.x + A[1] * q.y, A[2] * q.x + A[3] * q.y);
                const double D = t1.x * t2.y - t1.y * t2.x;
                if (std::fabs(D) < 1e-6 * t1.length() * t2.length()) continue; // the same way around
                Vec2 r2(std::round(t2.x), std::round(t2.y));
                if (std::fabs(r2.y) < 0.5) r2.y = t2.y >= 0 ? 1 : -1;
                // B with B t1 = t1, B t2 = r2: B = [t1 r2] [t1 t2]^-1
                const double i00 = t2.y / D, i01 = -t2.x / D, i10 = -t1.y / D, i11 = t1.x / D;
                const double B[4] = {t1.x * i00 + r2.x * i10, t1.x * i01 + r2.x * i11, t1.y * i00 + r2.y * i10, t1.y * i01 + r2.y * i11};
                const double N[4] = {B[0] * A[0] + B[1] * A[2], B[0] * A[1] + B[1] * A[3], B[2] * A[0] + B[3] * A[2], B[2] * A[1] + B[3] * A[3]};
                std::copy(N, N + 4, A);
                res.tilesAround2 = (int)std::lround(std::fabs(r2.y));
                break;
            }
        }
        for (auto& [f, t] : maps) {
            applyLinear(t, A[0], A[1], A[2], A[3]);
            t.shared = true;
            m.faces[f].front.tex = t;
            m.faces[f].back.tex = t;
            ++res.faces;
        }
        ++res.surfaces;
    }
    m.touch();
    return res;
}

void retileSide(FaceSide& s, const Material* from, const Material* to) {
    if (!s.tex.valid) return;
    if (!s.tex.shared) {
        s.tex.valid = false;
        return;
    }
    double w0 = 1, h0 = 1, w1 = 1, h1 = 1;
    if (from) from->tileSize(w0, h0);
    if (to) to->tileSize(w1, h1);
    s.tex.u = s.tex.u * (w0 / w1);
    s.tex.v = s.tex.v * (h0 / h1);
}

} // namespace forma
