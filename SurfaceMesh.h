// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - a Forma mesh as the renderer draws it (its faces' triangles, its smooth normals) and what its materials
// make of it (core/SurfaceGen): shared by the renderer and by Bake Materials, so a bake keeps exactly what was shown.
#pragma once

#include "Mesh.h"
#include "SurfaceGen.h"

#include <array>
#include <functional>
#include <unordered_map>
#include <vector>

namespace forma {

// (vertex, face) -> the vertex's normal on that face, smoothed across soft and smooth edges; where there is none,
// the face's own. Key: vertex << 32 | face.
std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m);
inline uint64_t vertexFaceKey(Id v, Id f) { return (uint64_t(uint32_t(v)) << 32) | uint32_t(f); }
// Each shown face's triangles, wound round its front (empty for dead and hidden faces).
std::vector<std::vector<std::array<Id, 3>>> triangulateFaces(const Mesh& m);
// What the materials make of the mesh's surface; false when they make nothing.
bool generateMeshSurface(const Mesh& m, const std::vector<Material>& materials, const std::vector<std::vector<std::array<Id, 3>>>& faceTris,
                         const std::unordered_map<uint64_t, Vec3>& smoothN, const std::function<const HeightImage*(Id)>& height,
                         SurfaceOut& out);

} // namespace forma
