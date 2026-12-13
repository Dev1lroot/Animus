// SPDX-License-Identifier: AGPL-3.0-or-later
#include "SurfaceMesh.h"

#include "Triangulate.h"

#include <algorithm>
#include <numeric>

namespace animus {

namespace {

bool smoothCorner(const Mesh& m, Id v) {
    for (Id e : m.vertexEdges(v))
        if (m.edges[e].alive && (m.edges[e].soft || m.edges[e].smooth)) return true;
    return false;
}

// group the faces round vertex v connected through soft/smooth edges and average their normals
void smoothNormalsAt(const Mesh& m, Id v, std::unordered_map<uint64_t, Vec3>& smoothN) {
    std::vector<Id> fs;
    for (Id e : m.vertexEdges(v))
        for (Id f : m.edgeFaces(e))
            if (m.faces[f].alive && std::find(fs.begin(), fs.end(), f) == fs.end()) fs.push_back(f);
    if (fs.size() < 2) return;
    std::vector<int> parent(fs.size());
    std::iota(parent.begin(), parent.end(), 0);
    std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
    auto idx = [&](Id f) { return int(std::find(fs.begin(), fs.end(), f) - fs.begin()); };
    for (Id e : m.vertexEdges(v)) {
        const Edge& E = m.edges[e];
        if (!E.alive || !(E.soft || E.smooth)) continue;
        const auto& ef = m.edgeFaces(e);
        if (ef.size() != 2) continue;
        // Only smooth if the two faces are consistently oriented.
        if (m.faces[ef[0]].normal.dot(m.faces[ef[1]].normal) < -0.2) continue;
        parent[find(idx(ef[0]))] = find(idx(ef[1]));
    }
    std::unordered_map<int, Vec3> sum;
    for (size_t i = 0; i < fs.size(); ++i) sum[find((int)i)] += m.faces[fs[i]].normal * m.faceArea(fs[i]) + m.faces[fs[i]].normal * 1e-9;
    for (size_t i = 0; i < fs.size(); ++i) smoothN[vertexFaceKey(v, fs[i])] = sum[find((int)i)].normalized();
}

} // namespace

std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m) {
    std::unordered_map<uint64_t, Vec3> smoothN;
    std::vector<char> smoothVertex(m.vertices.size(), 0);
    for (const Edge& e : m.edges)
        if (e.alive && (e.soft || e.smooth)) smoothVertex[e.v[0]] = smoothVertex[e.v[1]] = 1;
    for (Id v = 0; v < (Id)m.vertices.size(); ++v)
        if (smoothVertex[v] && m.vertices[v].alive) smoothNormalsAt(m, v, smoothN);
    return smoothN;
}

std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m, const std::vector<Id>& faces) {
    std::unordered_map<uint64_t, Vec3> smoothN;
    std::vector<Id> corners;
    for (Id f : faces) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        corners.insert(corners.end(), F.outer.begin(), F.outer.end());
        for (const auto& h : F.holes) corners.insert(corners.end(), h.begin(), h.end());
    }
    std::sort(corners.begin(), corners.end());
    corners.erase(std::unique(corners.begin(), corners.end()), corners.end());
    for (Id v : corners)
        if (m.vertices[v].alive && smoothCorner(m, v)) smoothNormalsAt(m, v, smoothN);
    return smoothN;
}

std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m, const std::vector<Id>& faces, const std::vector<Id>& around) {
    std::unordered_map<uint64_t, Vec3> smoothN;
    // the faces round each corner
    std::unordered_map<Id, std::vector<Id>> round;
    for (Id f : faces) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        for (Id v : F.outer) round[v];
        for (const auto& h : F.holes)
            for (Id v : h) round[v];
    }
    auto addFace = [&](Id f, const std::vector<Id>& L) {
        for (Id v : L)
            if (auto it = round.find(v); it != round.end() && (it->second.empty() || it->second.back() != f)) it->second.push_back(f);
    };
    for (Id f : around) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        addFace(f, F.outer);
        for (const auto& h : F.holes) addFace(f, h);
    }
    // each corner's neighbours along the faces' loops, and the faces on each edge there
    std::vector<std::pair<Id, Id>> edgeFace;   // (other end, face)
    for (auto& [v, fs] : round) {
        std::sort(fs.begin(), fs.end());
        fs.erase(std::unique(fs.begin(), fs.end()), fs.end());
        if (fs.size() < 2) continue;
        edgeFace.clear();
        auto loopEdges = [&](Id f, const std::vector<Id>& L) {
            const size_t n = L.size();
            for (size_t i = 0; i < n; ++i)
                if (L[i] == v) {
                    edgeFace.push_back({L[(i + 1) % n], f});
                    edgeFace.push_back({L[(i + n - 1) % n], f});
                }
        };
        for (Id f : fs) {
            loopEdges(f, m.faces[f].outer);
            for (const auto& h : m.faces[f].holes) loopEdges(f, h);
        }
        std::sort(edgeFace.begin(), edgeFace.end());
        edgeFace.erase(std::unique(edgeFace.begin(), edgeFace.end()), edgeFace.end());
        std::vector<int> parent(fs.size());
        std::iota(parent.begin(), parent.end(), 0);
        std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
        auto idx = [&](Id f) { return int(std::lower_bound(fs.begin(), fs.end(), f) - fs.begin()); };
        bool smooth = false;
        for (size_t i = 0; i < edgeFace.size();) {
            size_t j = i;
            while (j < edgeFace.size() && edgeFace[j].first == edgeFace[i].first) ++j;
            const Id e = m.findEdge(v, edgeFace[i].first);
            if (e != kNone && m.edges[e].alive && (m.edges[e].soft || m.edges[e].smooth)) {
                smooth = true;
                // Only smooth if the two faces are consistently oriented.
                if (j - i == 2 && m.faces[edgeFace[i].second].normal.dot(m.faces[edgeFace[i + 1].second].normal) >= -0.2)
                    parent[find(idx(edgeFace[i].second))] = find(idx(edgeFace[i + 1].second));
            }
            i = j;
        }
        if (!smooth) continue;
        std::unordered_map<int, Vec3> sum;
        for (size_t i = 0; i < fs.size(); ++i) sum[find((int)i)] += m.faces[fs[i]].normal * m.faceArea(fs[i]) + m.faces[fs[i]].normal * 1e-9;
        for (size_t i = 0; i < fs.size(); ++i) smoothN[vertexFaceKey(v, fs[i])] = sum[find((int)i)].normalized();
    }
    return smoothN;
}

std::vector<std::array<Id, 3>> faceTriangles(const Mesh& m, Id f) {
    std::vector<std::array<Id, 3>> out;
    const Face& F = m.faces[f];
    if (!F.alive || F.hidden) return out;
    Vec3 u, v;
    planeBasis(F.normal, u, v);
    std::vector<std::vector<Vec2>> loops;
    std::vector<Id> flat;
    auto add = [&](const std::vector<Id>& L) {
        std::vector<Vec2> l;
        for (Id id : L) {
            l.emplace_back(m.pos(id).dot(u), m.pos(id).dot(v));
            flat.push_back(id);
        }
        loops.push_back(std::move(l));
    };
    add(F.outer);
    for (const auto& h : F.holes) add(h);
    for (auto t : triangulatePolygon(loops)) {
        const Vec3 n3 = (m.pos(flat[t[1]]) - m.pos(flat[t[0]])).cross(m.pos(flat[t[2]]) - m.pos(flat[t[0]]));
        if (n3.dot(F.normal) < 0) std::swap(t[1], t[2]);
        out.push_back({flat[t[0]], flat[t[1]], flat[t[2]]});
    }
    return out;
}

std::vector<std::vector<std::array<Id, 3>>> triangulateFaces(const Mesh& m) {
    std::vector<std::vector<std::array<Id, 3>>> out(m.faces.size());
    for (Id f = 0; f < (Id)m.faces.size(); ++f) out[f] = faceTriangles(m, f);
    return out;
}

bool materialsMakeSurface(const std::vector<Material>& materials) {
    for (const Material& mm : materials)
        if (mm.surface.geometry() || shaderDisplaceDetail(mm) > 0) return true;
    return false;
}

bool generateMeshSurface(const Mesh& m, const std::vector<Material>& materials, const std::vector<Id>& faces,
                         const std::vector<std::vector<std::array<Id, 3>>>& faceTris, const std::unordered_map<uint64_t, Vec3>& smoothN,
                         const std::function<const HeightImage*(Id)>& height, SurfaceOut& out, const SurfaceLimits& lim) {
    out = SurfaceOut();
    std::vector<double> displace(materials.size(), 0);
    bool any = false;
    for (size_t i = 0; i < materials.size(); ++i) {
        displace[i] = shaderDisplaceDetail(materials[i]);
        if (materials[i].surface.geometry() || displace[i] > 0) any = true;
    }
    if (!any || faces.empty()) return false;
    auto mat = [&](int i) -> const Material* { return i >= 0 && i < (int)materials.size() ? &materials[i] : nullptr; };
    // The generator gets the faces and their corners numbered from 0; what it makes goes back to the mesh's numbers.
    std::unordered_map<Id, int> vLocal;
    std::vector<Id> vGlobal;
    auto lv = [&](Id v) {
        auto [it, fresh] = vLocal.try_emplace(v, (int)vGlobal.size());
        if (fresh) vGlobal.push_back(v);
        return it->second;
    };
    SurfaceMeshIn in;
    in.faces.resize(faces.size());
    for (size_t i = 0; i < faces.size(); ++i) {
        const Face& F = m.faces[faces[i]];
        in.faces[i] = {F.normal, F.front.material, F.back.material};
        if (faces[i] < (Id)faceTris.size())
            for (const auto& t : faceTris[faces[i]]) in.tris.push_back({{lv(t[0]), lv(t[1]), lv(t[2])}, (int)i});
    }
    in.verts.resize(vGlobal.size());
    bool painted = false;
    for (size_t i = 0; i < vGlobal.size(); ++i) {
        in.verts[i] = m.pos(vGlobal[i]);
        if (!m.vertices[vGlobal[i]].paint.empty()) painted = true;
    }
    if (painted) {
        in.paint.resize(vGlobal.size());
        for (size_t i = 0; i < vGlobal.size(); ++i)
            for (const PaintWeight& w : m.vertices[vGlobal[i]].paint) {
                in.paint[i].push_back({w.material, w.weight});
                if (w.scale != 1) {
                    if (in.paintScale.empty()) in.paintScale.resize(vGlobal.size());
                    in.paintScale[i].push_back({w.material, w.scale});
                }
            }
    }
    in.edgeKind = [&](int a, int b) {
        const Id e = m.findEdge(vGlobal[a], vGlobal[b]);
        if (e == kNone) return 0;
        return (m.edges[e].soft || m.edges[e].smooth) ? 1 : 2;
    };
    in.normal = [&](int v, int f) {
        auto it = smoothN.find(vertexFaceKey(vGlobal[v], faces[f]));
        return it != smoothN.end() ? it->second : m.faces[faces[f]].normal;
    };
    SurfaceMaterials sm;
    sm.spec = [&](int i) -> const SurfaceSpec* {
        const Material* mm = mat(i);
        return mm ? &mm->surface : nullptr;
    };
    sm.height = [&](int i) { return height ? height(i) : nullptr; };
    sm.uv = [&](int f, bool fr, int i, bool paint, const Vec3& p) {
        const Face& F = m.faces[faces[f]];
        return paint ? projectedTexCoord(F, fr, p, mat(i)) : faceTexCoord(F, fr, p, mat(i));
    };
    sm.tile = [&](int i) {
        double w = 1, h = 1;
        if (const Material* mm = mat(i)) mm->tileSize(w, h);
        return Vec2(w, h);
    };
    sm.overlay = [&](int i) {
        const Material* mm = mat(i);
        return mm && mm->surfaceOnly;
    };
    sm.displace = [&](int i) { return i >= 0 && i < (int)displace.size() ? displace[size_t(i)] : 0.0; };
    if (!surfaceNeeded(in, sm)) return false;
    SurfaceOut local;
    generateSurface(in, sm, local, lim);
    out.verts = std::move(local.verts);
    out.paint = std::move(local.paint);
    for (auto& [f, tris] : local.faceTris) out.faceTris[faces[f]] = std::move(tris);
    for (const auto& [f, fr] : local.reliefFront) out.reliefFront[faces[f]] = fr;
    out.pieces = std::move(local.pieces);
    for (SurfacePiece& pc : out.pieces) pc.face = faces[pc.face];
    out.truncated = local.truncated;
    return true;
}

bool generateMeshSurface(const Mesh& m, const std::vector<Material>& materials, const std::vector<std::vector<std::array<Id, 3>>>& faceTris,
                         const std::unordered_map<uint64_t, Vec3>& smoothN, const std::function<const HeightImage*(Id)>& height,
                         SurfaceOut& out) {
    out = SurfaceOut();
    bool any = false;
    std::vector<double> displace(materials.size(), 0);   // (a shader that moves its surface: its faces cut for it)
    for (size_t i = 0; i < materials.size(); ++i) {
        displace[i] = shaderDisplaceDetail(materials[i]);
        if (materials[i].surface.geometry() || displace[i] > 0) any = true;
    }
    if (!any) return false;
    auto mat = [&](int i) -> const Material* { return i >= 0 && i < (int)materials.size() ? &materials[i] : nullptr; };
    SurfaceMeshIn in;
    in.verts.resize(m.vertices.size());
    bool painted = false;
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        in.verts[i] = m.vertices[i].p;
        if (!m.vertices[i].paint.empty()) painted = true;
    }
    if (painted) {
        in.paint.resize(m.vertices.size());
        for (size_t i = 0; i < m.vertices.size(); ++i)
            for (const PaintWeight& w : m.vertices[i].paint) {
                in.paint[i].push_back({w.material, w.weight});
                if (w.scale != 1) {
                    if (in.paintScale.empty()) in.paintScale.resize(m.vertices.size());
                    in.paintScale[i].push_back({w.material, w.scale});
                }
            }
    }
    in.faces.resize(m.faces.size());
    for (Id f = 0; f < (Id)m.faces.size(); ++f) {
        const Face& F = m.faces[f];
        in.faces[f] = {F.normal, F.front.material, F.back.material};
        if (f < (Id)faceTris.size())
            for (const auto& t : faceTris[f]) in.tris.push_back({{t[0], t[1], t[2]}, f});
    }
    in.edgeKind = [&](int a, int b) {
        const Id e = m.findEdge(a, b);
        if (e == kNone) return 0;
        return (m.edges[e].soft || m.edges[e].smooth) ? 1 : 2;
    };
    in.normal = [&](int v, int f) {
        auto it = smoothN.find(vertexFaceKey(v, f));
        return it != smoothN.end() ? it->second : m.faces[f].normal;
    };
    SurfaceMaterials sm;
    sm.spec = [&](int i) -> const SurfaceSpec* {
        const Material* mm = mat(i);
        return mm ? &mm->surface : nullptr;
    };
    sm.height = [&](int i) { return height ? height(i) : nullptr; };
    sm.uv = [&](int f, bool fr, int i, bool paint, const Vec3& p) {
        return paint ? projectedTexCoord(m.faces[f], fr, p, mat(i)) : faceTexCoord(m.faces[f], fr, p, mat(i));
    };
    sm.tile = [&](int i) {
        double w = 1, h = 1;
        if (const Material* mm = mat(i)) mm->tileSize(w, h);
        return Vec2(w, h);
    };
    sm.overlay = [&](int i) {
        const Material* mm = mat(i);
        return mm && mm->surfaceOnly;
    };
    sm.displace = [&](int i) { return i >= 0 && i < (int)displace.size() ? displace[size_t(i)] : 0.0; };
    if (!surfaceNeeded(in, sm)) return false;
    generateSurface(in, sm, out);
    return true;
}

} // namespace animus
