// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Terrain.h"

#include "Triangulate.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace animus {

namespace {

// Faces converted to triangles must roughly face the brush direction, so a
// wall standing on a sculpted ground keeps its shape.
constexpr double kFacingCos = 0.3;
// Vertices farther than this many radii along the brush direction are
// outside the brush (e.g. the floor under a table top).
constexpr double kAxialRadii = 3.0;
constexpr int kMaxSplitsPerStep = 20000;
// Flatten snaps its plane to a world axis closer than ~25 degrees.
constexpr double kSnapCos = 0.9;
// Paint mode: opacity laid down per second at the brush centre.
constexpr double kPaintRate = 3.0;
// Painted weights below this are dropped; a vertex keeps at most this many.
constexpr float kMinWeight = 1.0f / 512;
constexpr size_t kMaxLayers = 4;

Vec3 loopNormal(const Mesh& m, const std::vector<Id>& loop) {
    return newellNormal((int)loop.size(), [&](int i) { return m.pos(loop[i]); });
}

// Smallest distance from p to face f (its plane region including holes).
double faceDistance(const Mesh& m, Id f, const Vec3& p) {
    Plane P = m.facePlane(f);
    double h = P.distance(p);
    Vec3 q = p - P.n * h;
    if (m.pointInFace(f, q, true)) return std::fabs(h);
    double best = 1e300;
    const Face& F = m.faces[f];
    auto loop = [&](const std::vector<Id>& L) {
        for (size_t i = 0; i < L.size(); ++i)
            best = std::min(best, distancePointSegment(m.pos(L[i]), m.pos(L[(i + 1) % L.size()]), p));
    };
    loop(F.outer);
    for (const auto& hl : F.holes) loop(hl);
    return best;
}

} // namespace

double terrainFalloff(double d, double radius, double hardness) {
    if (radius <= 0 || d >= radius) return 0;
    const double inner = std::clamp(hardness, 0.0, 0.95);
    const double t = d / radius;
    if (t <= inner) return 1;
    const double s = (t - inner) / (1 - inner);
    return 0.5 * (1 + std::cos(kPi * s));
}

std::vector<Id> triangulateFace(Mesh& m, Id f) {
    if (f < 0 || f >= (Id)m.faces.size() || !m.faces[f].alive) return {};
    Face proto = m.faces[f];
    if (proto.outer.size() == 3 && proto.holes.empty()) return {f};

    std::vector<Id> ids = proto.outer;
    for (const auto& h : proto.holes) ids.insert(ids.end(), h.begin(), h.end());
    Vec3 u, v;
    planeBasis(proto.normal, u, v);
    const Vec3 o = m.pos(ids[0]);
    std::vector<std::vector<Vec2>> loops;
    std::vector<Vec2> flat;
    auto to2 = [&](Id id) {
        Vec3 d = m.pos(id) - o;
        return Vec2{d.dot(u), d.dot(v)};
    };
    for (const auto* L : {&proto.outer}) {
        loops.emplace_back();
        for (Id id : *L) loops.back().push_back(to2(id));
    }
    for (const auto& h : proto.holes) {
        loops.emplace_back();
        for (Id id : h) loops.back().push_back(to2(id));
    }
    for (const auto& L : loops) flat.insert(flat.end(), L.begin(), L.end());

    std::vector<std::array<int, 3>> tris = triangulatePolygon(loops);
    if (tris.empty()) return {f};
    // Every triangle keeps projecting the texture the way the whole face did,
    // so it stays continuous however the triangles tilt later.
    if (proto.front.axis.length2() < 0.5) proto.front.axis = proto.normal;
    if (proto.back.axis.length2() < 0.5) proto.back.axis = -proto.normal;

    flipDegenerateTriangles(flat, tris);

    std::vector<Id> out;
    for (const auto& t : tris) {
        std::vector<Id> loop = {ids[t[0]], ids[t[1]], ids[t[2]]};
        if (loop[0] == loop[1] || loop[1] == loop[2] || loop[0] == loop[2]) continue;
        Vec3 n = loopNormal(m, loop);
        if (n.length() < 1e-14) continue;
        if (n.dot(proto.normal) < 0) {
            std::reverse(loop.begin(), loop.end());
            n = -n;
        }
        for (size_t i = 0; i < 3; ++i) {
            Id a = loop[i], b = loop[(i + 1) % 3];
            if (m.findEdge(a, b) != kNone) continue;
            Id e = m.addEdgeRaw(a, b);
            m.edges[e].soft = m.edges[e].smooth = true;
        }
        Face F = proto;
        F.outer = std::move(loop);
        F.holes.clear();
        F.normal = n.normalized();
        if (out.empty()) {
            m.faces[f] = std::move(F);
            out.push_back(f);
        } else {
            m.faces.push_back(std::move(F));
            out.push_back((Id)m.faces.size() - 1);
        }
    }
    if (out.empty()) return {f};
    m.touch();
    return out;
}

void paintVertex(Vertex& v, Id mat, double amount, const std::vector<char>* overlay) {
    const float a = (float)std::clamp(amount, 0.0, 1.0);
    if (a <= 0) return;
    auto isSurface = [&](Id m) { return overlay && m >= 0 && m < (Id)overlay->size() && (*overlay)[m]; };
    // the surfaces painted here: kept aside, as they are
    std::vector<PaintWeight> surfaces;
    for (const PaintWeight& w : v.paint)
        if (isSurface(w.material)) surfaces.push_back(w);
    std::erase_if(v.paint, [&](const PaintWeight& w) { return isSurface(w.material); });
    bool found = false;
    for (PaintWeight& w : v.paint) {
        w.weight *= 1 - a;
        if (w.material == mat) {
            w.weight += a;
            found = true;
        }
    }
    if (!found && mat != kNone) v.paint.push_back({mat, a});
    std::erase_if(v.paint, [](const PaintWeight& w) { return w.weight < kMinWeight; });
    if (v.paint.size() > kMaxLayers) {
        std::sort(v.paint.begin(), v.paint.end(), [](const auto& x, const auto& y) { return x.weight > y.weight; });
        v.paint.resize(kMaxLayers);
    }
    v.paint.insert(v.paint.end(), surfaces.begin(), surfaces.end());
}

void paintSurfaceVertex(Vertex& v, Id surface, double amount, double density, double scale) {
    const float a = (float)std::clamp(amount, 0.0, 1.0);
    if (a <= 0 || surface == kNone) return;
    auto it = std::find_if(v.paint.begin(), v.paint.end(), [&](const PaintWeight& w) { return w.material == surface; });
    if (it == v.paint.end()) {
        if (density <= 0) return;
        if (v.paint.size() >= 2 * kMaxLayers) return;   // (four textures and four surfaces at most)
        v.paint.push_back({surface, 0, (float)scale});
        it = v.paint.end() - 1;
    }
    it->weight += (float(std::clamp(density, 0.0, 1.0)) - it->weight) * a;
    it->scale = std::clamp(it->scale + ((float)scale - it->scale) * a, 0.05f, 20.0f);   // (a fresh patch: at once)
    if (it->weight < kMinWeight) v.paint.erase(it);
}

Vec3 terrainNormal(const Mesh& m, const Vec3& center, Id face, const Vec3& toViewer, double radius) {
    if (face < 0 || face >= (Id)m.faces.size() || !m.faces[face].alive) return Vec3(0, 0, 1);
    Vec3 nh = m.faces[face].normal;
    if (nh.dot(toViewer) < 0) nh = -nh;
    Vec3 sum = nh * 1e-9;
    for (Id f = 0; f < (Id)m.faces.size(); ++f) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        double w;
        if (f == face) {
            w = 1;
        } else {
            if (F.outer.size() != 3 || !F.holes.empty()) continue;
            Vec3 c = (m.pos(F.outer[0]) + m.pos(F.outer[1]) + m.pos(F.outer[2])) / 3.0;
            w = terrainFalloff((c - center).length(), radius, 0.0);
            if (w <= 0) continue;
        }
        Vec3 n = F.normal;
        if (n.dot(nh) < 0) n = -n;
        sum += n * (w * std::max(m.faceArea(f), 1e-12));
    }
    Vec3 n = sum.normalized();
    return n.length2() > 0.5 ? n : nh;
}

bool TerrainStroke::begin(Mesh& m, const Vec3& hit, Id face, const Vec3& toViewer) {
    if (face < 0 || face >= (Id)m.faces.size() || !m.faces[face].alive) return false;
    dir_ = terrainNormal(m, hit, face, toViewer, brush_.radius);
    if (mode_ == TerrainMode::Flatten) {
        // Flatten levels to a height: on a roughly level (or upright) patch
        // the plane snaps to the world axis instead of following the bumps.
        for (int i = 0; i < 3; ++i)
            if (std::fabs(dir_[i]) >= kSnapCos) {
                Vec3 a;
                a[i] = dir_[i] > 0 ? 1 : -1;
                dir_ = a;
            }
    }
    if (mode_ == TerrainMode::Water) dir_ = terrainVertical(dir_);   // (a pond is dug straight down)
    origin_ = hit;
    syncedRevision_ = 0;
    startStep(m);
    refine(m, hit, face);
    endStep(m);
    shareTextureAxis(m, face);
    syncedRevision_ = m.revision;
    return true;
}

void TerrainStroke::sync(const Mesh& m) {
    if (syncedRevision_ == m.revision && edgeFaces_.size() == m.edges.size() && faceUse_.size() == m.vertices.size()) return;
    buildAdjacency(m);
    faceUse_.assign(m.vertices.size(), 0);
    ngonUse_.assign(m.vertices.size(), 0);
    ngons_.clear();
    for (Id f = 0; f < (Id)m.faces.size(); ++f) {
        if (!m.faces[f].alive) continue;
        countFace(m, f, 1);
        if (!isTri(m, f)) ngons_.push_back(f);
    }
}

void TerrainStroke::startStep(Mesh& m) {
    sync(m);
    m.beginLocalChange();
    changed_ = topology_ = false;
    masksOnly_ = mode_ == TerrainMode::Paint;   // (until a vertex changes)
    dmn_ = Vec3(1e300, 1e300, 1e300);
    dmx_ = -dmn_;
}

void TerrainStroke::endStep(Mesh& m) {
    if (changed_) m.endLocalChange(dmn_, dmx_, topology_, masksOnly_);
    syncedRevision_ = m.revision;
}

void TerrainStroke::grow(const Vec3& p) {
    masksOnly_ = false;   // (a vertex moved, painted or added)
    dmn_ = Vec3(std::min(dmn_.x, p.x), std::min(dmn_.y, p.y), std::min(dmn_.z, p.z));
    dmx_ = Vec3(std::max(dmx_.x, p.x), std::max(dmx_.y, p.y), std::max(dmx_.z, p.z));
    changed_ = true;
}

void TerrainStroke::growFace(const Mesh& m, Id f) {
    const Face& F = m.faces[f];
    for (Id v : F.outer) grow(m.pos(v));
    for (const auto& h : F.holes)
        for (Id v : h) grow(m.pos(v));
}

void TerrainStroke::countFace(const Mesh& m, Id f, int d) {
    const Face& F = m.faces[f];
    if (!F.alive) return;
    if (faceUse_.size() < m.vertices.size()) {
        faceUse_.resize(m.vertices.size(), 0);
        ngonUse_.resize(m.vertices.size(), 0);
    }
    const bool tri = F.outer.size() == 3 && F.holes.empty();
    auto add = [&](const std::vector<Id>& L) {
        for (Id v : L) {
            faceUse_[v] += d;
            if (!tri) ngonUse_[v] += d;
        }
    };
    add(F.outer);
    for (const auto& h : F.holes) add(h);
}

void TerrainStroke::finish(Mesh& m, const Vec3& center) {
    startStep(m);
    refine(m, center);
    endStep(m);
}

// Вычисляет целевую длину ребра на основе кривизны (разницы нормалей соседей) и базового шага
double targetEdgeLength(const Mesh& m, Id e, const std::vector<std::vector<Id>>& edgeFaces, double baseDetail, double minDetail, double maxDetail) {
    const Edge& E = m.edges[e];
    if (!E.alive) return baseDetail;

    // Если у ребра есть соседние треугольники, оценим угол между ними (кривизну)
    const auto& faces = edgeFaces[e];
    if (faces.size() == 2) {
        Id f1 = faces[0];
        Id f2 = faces[1];
        if (f1 >= 0 && f2 >= 0 && f1 < (Id)m.faces.size() && f2 < (Id)m.faces.size()) {
            Vec3 n1 = m.faces[f1].normal;
            Vec3 n2 = m.faces[f2].normal;
            double dot = std::clamp(n1.dot(n2), -1.0, 1.0);
            double angle = std::acos(dot); // Угол изгиба между полигонами

            // Чем выше угол (сильнее искривление), тем меньше должна быть длина ребра (выше детализация)
            // При нулевом угле берем baseDetail, при сильном изгибе уменьшаем вплоть до minDetail
            double curvatureFactor = 1.0 / (1.0 + 5.0 * angle); 
            return std::clamp(baseDetail * curvatureFactor, minDetail, maxDetail);
        }
    }
    return baseDetail;
}

void TerrainStroke::shareTextureAxis(Mesh& m, Id start) {
    // Triangles sculpted before texture axes existed project along their own
    // tilted normals, which shows seams. Give the connected triangles without
    // an axis the nearest world axis (the ground's, usually) instead.
    if (!isTri(m, start)) return;
    Vec3 axis;
    {
        const Vec3 n = m.faces[start].normal;
        int best = 0;
        for (int i = 1; i < 3; ++i)
            if (std::fabs(dir_[i]) > std::fabs(dir_[best])) best = i;
        axis[best] = n[best] < 0 ? -1 : 1;
    }
    std::vector<char> seen(m.faces.size(), 0);
    std::vector<Id> stack = {start};
    seen[start] = 1;
    bool changed = false;
    while (!stack.empty()) {
        const Id f = stack.back();
        stack.pop_back();
        Face& F = m.faces[f];
        if (F.front.axis.length2() < 0.5) F.front.axis = axis, changed = true;
        if (F.back.axis.length2() < 0.5) F.back.axis = -axis, changed = true;
        for (size_t i = 0; i < 3; ++i) {
            const Id e = m.findEdge(F.outer[i], F.outer[(i + 1) % 3]);
            if (e == kNone) continue;
            for (Id g : edgeFaces_[e]) {
                if (seen[g] || !isTri(m, g)) continue;
                seen[g] = 1;
                const Face& G = m.faces[g];
                // Only spread through triangles that still lack an axis.
                if (G.front.axis.length2() > 0.5 && G.back.axis.length2() > 0.5) continue;
                stack.push_back(g);
            }
        }
    }
    if (changed) m.touch();   // (the whole connected ground may have changed: no local change)
}

bool TerrainStroke::isTri(const Mesh& m, Id f) const {
    const Face& F = m.faces[f];
    return F.alive && F.outer.size() == 3 && F.holes.empty();
}

void TerrainStroke::buildAdjacency(const Mesh& m) {
    edgeFaces_.assign(m.edges.size(), {});
    for (Id f = 0; f < (Id)m.faces.size(); ++f) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        auto add = [&](const std::vector<Id>& L) {
            for (size_t i = 0; i < L.size(); ++i) {
                Id e = m.findEdge(L[i], L[(i + 1) % L.size()]);
                if (e != kNone) edgeFaces_[e].push_back(f);
            }
        };
        add(F.outer);
        for (const auto& h : F.holes) add(h);
    }
}

Id TerrainStroke::longestEdge(const Mesh& m, Id f) const {
    const auto& L = m.faces[f].outer;
    Id best = kNone;
    double bl = -1;
    for (size_t i = 0; i < 3; ++i) {
        Id a = L[i], b = L[(i + 1) % 3];
        double l = (m.pos(b) - m.pos(a)).length2();
        if (l > bl) { bl = l; best = m.findEdge(a, b); }
    }
    return best;
}

void TerrainStroke::bisect(Mesh& m, Id e) {
    const Id a = m.edges[e].v[0], b = m.edges[e].v[1];
    const std::vector<Id> faces = edgeFaces_[e];
    for (Id f : faces) {
        countFace(m, f, -1);
        growFace(m, f);
    }
    topology_ = true;
    const Id v = m.addVertexRaw((m.pos(a) + m.pos(b)) * 0.5);
    // Painted textures blend linearly along the edge, like the GPU shows them.
    for (Id end : {a, b})
        for (const PaintWeight& w : m.vertices[end].paint) {
            auto& P = m.vertices[v].paint;
            auto it = std::find_if(P.begin(), P.end(), [&](const PaintWeight& x) { return x.material == w.material; });
            if (it == P.end()) P.push_back({w.material, w.weight * 0.5f, w.scale});
            else it->weight += w.weight * 0.5f, it->scale = (it->scale + w.scale) * 0.5f;
        }
    m.splitEdge(e, v, &faces);
    // e now runs a-v; the second half v-b was appended.
    const Id ev = m.findEdge(v, b);
    edgeFaces_.resize(m.edges.size());
    if (ev != kNone) edgeFaces_[ev] = faces;
    --splitBudget_;

    for (Id f : faces) {
        Face& F = m.faces[f];
        if (F.outer.size() != 4 || !F.holes.empty()) { // n-gon neighbour: v just joins its loop
            countFace(m, f, 1);
            continue;
        }
        const auto q = F.outer;
        const int i = int(std::find(q.begin(), q.end(), v) - q.begin());
        if (i >= 4) {
            countFace(m, f, 1);
            continue;
        }
        const Id next = q[(i + 1) % 4], opp = q[(i + 2) % 4], prev = q[(i + 3) % 4];
        Face G = F;
        F.outer = {prev, v, opp};
        G.outer = {v, next, opp};
        m.faces.push_back(std::move(G));
        const Id g = (Id)m.faces.size() - 1;
        m.recomputeNormal(f);
        m.recomputeNormal(g);
        Id d = m.addEdgeRaw(v, opp);
        m.edges[d].soft = m.edges[d].smooth = true;
        edgeFaces_.resize(m.edges.size());
        edgeFaces_[d] = {f, g};
        // Edges of the new half now belong to g instead of f.
        for (Id moved : {m.findEdge(v, next), m.findEdge(next, opp)}) {
            if (moved == kNone) continue;
            for (Id& x : edgeFaces_[moved])
                if (x == f) x = g;
        }
        countFace(m, f, 1);
        countFace(m, g, 1);
    }
}

void TerrainStroke::refineEdge(Mesh& m, Id e, int depth) {
    // Longest-edge propagation: a neighbour whose longest edge is longer gets
    // that edge split first, so triangles never degrade into slivers.
    for (int guard = 0; guard < 8 && depth < 48; ++guard) {
        bool again = false;
        const double len = m.edgeLength(e);
        const std::vector<Id> faces = edgeFaces_[e];
        for (Id f : faces) {
            if (!isTri(m, f)) continue;
            Id l = longestEdge(m, f);
            if (l == kNone || l == e || m.edgeLength(l) <= len * (1 + 1e-9)) continue;
            refineEdge(m, l, depth + 1);
            again = true;
            break;
        }
        if (!again || splitBudget_ <= 0) break;
    }
    if (splitBudget_ > 0 && m.edges[e].alive) bisect(m, e);
}

void TerrainStroke::refine(Mesh& m, const Vec3& c, Id forceFace) {
    // The Material Brush paints pictures over the faces (PaintMask.h): it never makes them finer.
    if (mode_ == TerrainMode::Paint) return;
    const double R = brush_.radius;

    // Базовые параметры детализации (можно вынести в настройки кисти или константы)
    const double baseDetail = brush_.detail(); // например, желаемый размер в метрах (например, 1.0 метр)
    // Finest detail on curved parts: ~1 cm, but never finer than a density
    // set on the brush (it limits the triangles, Terrain.h).
    const double minDetail = brush_.density > 0 ? std::max(0.01, 1.0 / brush_.density) : 0.01;
    const double maxDetail = baseDetail * 4.0; // Максимальное разрежение на ровных участках

    // Конвертируем n-гоны под кистью
    for (size_t i = 0; i < ngons_.size();) {
        const Id f = ngons_[i];
        if (!m.faces[f].alive || isTri(m, f)) {
            ngons_[i] = ngons_.back();
            ngons_.pop_back();
            continue;
        }
        ++i;
        if (f != forceFace) {
            if (mode_ != TerrainMode::Paint && mode_ != TerrainMode::Surface && std::fabs(m.faces[f].normal.dot(dir_)) < kFacingCos) continue;
            // (its box first: most n-gons are far away)
            Vec3 mn(1e300, 1e300, 1e300), mx = -mn;
            for (Id v : m.faces[f].outer) {
                const Vec3& p = m.pos(v);
                mn = Vec3(std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z));
                mx = Vec3(std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z));
            }
            const Vec3 q(std::clamp(c.x, mn.x, mx.x), std::clamp(c.y, mn.y, mx.y), std::clamp(c.z, mn.z, mx.z));
            if ((q - c).length() >= R) continue;
            if (faceDistance(m, f, c) >= R) continue;
        }
        // the face's edges lose it, the triangles' edges gain them
        const Face before = m.faces[f];
        auto unlink = [&](const std::vector<Id>& L) {
            for (size_t k = 0; k < L.size(); ++k) {
                const Id e = m.findEdge(L[k], L[(k + 1) % L.size()]);
                if (e != kNone && e < (Id)edgeFaces_.size()) std::erase(edgeFaces_[e], f);
            }
        };
        countFace(m, f, -1);
        growFace(m, f);
        const std::vector<Id> tris = triangulateFace(m, f);
        if (tris.size() == 1 && m.faces[f].outer == before.outer && m.faces[f].holes == before.holes) {
            countFace(m, f, 1);   // (it could not be made triangles)
            continue;
        }
        unlink(before.outer);
        for (const auto& h : before.holes) unlink(h);
        edgeFaces_.resize(m.edges.size());
        for (Id g : tris) {
            countFace(m, g, 1);
            const auto& L = m.faces[g].outer;
            for (size_t k = 0; k < L.size(); ++k) {
                const Id e = m.findEdge(L[k], L[(k + 1) % L.size()]);
                if (e != kNone && std::find(edgeFaces_[e].begin(), edgeFaces_[e].end(), g) == edgeFaces_[e].end()) edgeFaces_[e].push_back(g);
            }
        }
        topology_ = true;
    }

    splitBudget_ = kMaxSplitsPerStep;

    // Итеративное адаптивное измельчение сетки. Only edges near the brush can be split: they are found once, and
    // each later pass looks at those and at the edges the splits made.
    const double reach = R + maxDetail;
    std::vector<Id> near;
    Id scanned = 0;
    for (int pass = 0; pass < 64 && splitBudget_ > 0; ++pass) {
        std::vector<Id> look;
        look.swap(near);
        for (Id e = scanned; e < (Id)m.edges.size(); ++e) look.push_back(e);
        scanned = (Id)m.edges.size();
        std::vector<std::pair<double, Id>> todo;
        for (Id e : look) {
            const Edge& E = m.edges[e];
            if (!E.alive) continue;
            const Vec3 &a = m.pos(E.v[0]), &b = m.pos(E.v[1]);
            // (its box against the brush first: cheap, and most edges are far)
            const Vec3 q(std::clamp(c.x, std::min(a.x, b.x), std::max(a.x, b.x)), std::clamp(c.y, std::min(a.y, b.y), std::max(a.y, b.y)),
                         std::clamp(c.z, std::min(a.z, b.z), std::max(a.z, b.z)));
            if ((q - c).length2() >= reach * reach) continue;
            near.push_back(e);
            const double len = (b - a).length();
            if (len <= minDetail) continue;

            // Вычисляем динамический целевой размер для этого конкретного ребра
            double targetLen = targetEdgeLength(m, e, edgeFaces_, baseDetail, minDetail, maxDetail);

            // Если текущая длина ребра больше целевой — добавляем в очередь на сплит
            if (len <= targetLen) continue;
            if (distancePointSegment(a, b, c) >= R + targetLen) continue;

            bool tri = false;
            for (Id f : edgeFaces_[e]) tri = tri || isTri(m, f);
            if (tri) todo.push_back({len, e});
        }
        if (todo.empty()) break;

        // Сортируем по длине, чтобы в первую очередь дробить самые длинные ребра
        std::sort(todo.begin(), todo.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        for (const auto& [len, e] : todo) {
            if (splitBudget_ <= 0) break;
            if (!m.edges[e].alive) continue;

            double targetLen = targetEdgeLength(m, e, edgeFaces_, baseDetail, minDetail, maxDetail);
            if (m.edgeLength(e) <= targetLen) continue;

            refineEdge(m, e, 0);
        }
    }
}

void TerrainStroke::apply(Mesh& m, const Vec3& c, double dt) {
    startStep(m);
    refine(m, c);
    const double R = brush_.radius;
    const double rate = brush_.force * dt;
    const bool painting = mode_ == TerrainMode::Paint || mode_ == TerrainMode::Surface;

    // Only vertices surrounded by triangles move: anything shared with an
    // n-gon face stays put so that face stays planar.
    if (painting) {
        paint(m, c, dt);
    } else if (rate > 0) {
        std::vector<char> moved(m.vertices.size(), 0);
        bool any = false;
        for (Id v = 0; v < (Id)m.vertices.size(); ++v) {
            if (movable(v) != 1 || !m.vertices[v].alive) continue;
            Vec3& p = m.vertices[v].p;
            const Vec3 rel = p - c;
            const double h = rel.dot(dir_);
            if (std::fabs(h) > kAxialRadii * R) continue;
            const double w = terrainFalloff((rel - dir_ * h).length(), R, brush_.hardness);
            if (w <= 0) continue;
            const double step = rate * w;
            const Vec3 was = p;
            switch (mode_) {
            case TerrainMode::Raise: p += dir_ * step; break;
            case TerrainMode::Lower: p -= dir_ * step; break;
            case TerrainMode::Water: {   // (down to a flat floor, never below it)
                const double off = (p - origin_).dot(dir_) + waterDepth_;
                if (off <= 1e-9) continue;
                p -= dir_ * std::min(off, step * 2);
                break;
            }
            case TerrainMode::Flatten: {
                const double off = (p - origin_).dot(dir_);
                if (std::fabs(off) < 1e-9) continue;
                p -= dir_ * std::clamp(off, -step, step);
                break;
            }
            case TerrainMode::Paint:
            case TerrainMode::Surface: break; // handled by paint()
            }
            grow(was);
            moved[v] = 1;
            any = true;
        }
        if (any) {
            // (the faces around a moved vertex: their normals, and so the smooth normals of all their corners)
            for (Id f = 0; f < (Id)m.faces.size(); ++f) {
                const Face& F = m.faces[f];
                if (!F.alive) continue;
                for (Id v : F.outer)
                    if (moved[v]) {
                        m.recomputeNormal(f);
                        growFace(m, f);
                        break;
                    }
            }
            m.markGeometryMoved();
        }
    }
    endStep(m);
}

void TerrainStroke::paint(Mesh& m, const Vec3& c, double dt) {
    const double R = brush_.radius;
    const double R2 = R * R;
    if (mode_ == TerrainMode::Paint) {
        // the faces the brush reaches (their boxes first: most are far)
        MaskBrush mb;
        mb.center = c;
        mb.radius = R;
        mb.hardness = brush_.hardness;
        mb.amount = kPaintRate * dt;
        mb.kind = paintColour_ ? MaskBrush::Colour : paintMat_ == kNone ? MaskBrush::Erase : MaskBrush::Material;
        mb.material = paintMat_;
        for (int i = 0; i < 3; ++i) mb.color[i] = colour_[i];
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            const Face& F = m.faces[f];
            if (!F.alive || F.hidden) continue;
            Vec3 lo(1e300, 1e300, 1e300), hi = -lo;
            for (Id v : F.outer) {
                const Vec3& p = m.pos(v);
                lo = Vec3(std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z));
                hi = Vec3(std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z));
            }
            const Vec3 q(std::clamp(c.x, lo.x, hi.x), std::clamp(c.y, lo.y, hi.y), std::clamp(c.z, lo.z, hi.z));
            if ((q - c).length2() >= R2) continue;
            if (paintFaceMask(m, f, mb, maskDensity_, owned_, dmn_, dmx_)) changed_ = true;
        }
        if (mb.kind != MaskBrush::Erase) return;
        // (erasing also wipes paint laid on the vertices before there were masks)
    }
    // A sphere around the brush centre, so painting wraps over ridges and corners.
    // Vertices of n-gon faces are skipped: their paint would smear over the whole face.
    for (Id v = 0; v < (Id)m.vertices.size(); ++v) {
        const Vec3& p = m.pos(v);
        const Vec3 d = p - c;
        if (std::fabs(d.x) >= R || std::fabs(d.y) >= R || std::fabs(d.z) >= R || d.length2() >= R2) continue;
        if (movable(v) != 1 || !m.vertices[v].alive) continue;
        const double w = terrainFalloff(d.length(), R, brush_.hardness);
        if (w <= 0) continue;
        if (mode_ == TerrainMode::Surface) paintSurfaceVertex(m.vertices[v], paintMat_, kPaintRate * dt * w, surfDensity_, surfScale_);
        else if (m.vertices[v].paint.empty()) continue;
        else paintVertex(m.vertices[v], paintMat_, kPaintRate * dt * w, &overlay_);
        grow(p);
    }
}

} // namespace animus
