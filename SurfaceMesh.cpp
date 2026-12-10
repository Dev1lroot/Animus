// SPDX-License-Identifier: AGPL-3.0-or-later
#include "SurfaceMesh.h"

#include "Triangulate.h"

#include <algorithm>
#include <numeric>

namespace forma {

std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m) {
    // group faces around each vertex connected through soft/smooth edges and average their normals
    std::unordered_map<uint64_t, Vec3> smoothN;
    std::vector<char> smoothVertex(m.vertices.size(), 0);
    for (const Edge& e : m.edges)
        if (e.alive && (e.soft || e.smooth)) smoothVertex[e.v[0]] = smoothVertex[e.v[1]] = 1;
    for (Id v = 0; v < (Id)m.vertices.size(); ++v) {
        if (!smoothVertex[v] || !m.vertices[v].alive) continue;
        std::vector<Id> fs;
        for (Id e : m.vertexEdges(v))
            for (Id f : m.edgeFaces(e))
                if (m.faces[f].alive && std::find(fs.begin(), fs.end(), f) == fs.end()) fs.push_back(f);
        if (fs.size() < 2) continue;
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
    return smoothN;
}

std::vector<std::vector<std::array<Id, 3>>> triangulateFaces(const Mesh& m) {
    std::vector<std::vector<std::array<Id, 3>>> out(m.faces.size());
    for (Id f = 0; f < (Id)m.faces.size(); ++f) {
        const Face& F = m.faces[f];
        if (!F.alive || F.hidden) continue;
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
            out[f].push_back({flat[t[0]], flat[t[1]], flat[t[2]]});
        }
    }
    return out;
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

} // namespace forma
