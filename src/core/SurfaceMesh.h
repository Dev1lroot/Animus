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

namespace animus {

// (vertex, face) -> the vertex's normal on that face, smoothed across soft and smooth edges; where there is none,
// the face's own. Key: vertex << 32 | face.
std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m);
// The same for the corners of the given faces only (every face round those corners counts, as above).
std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m, const std::vector<Id>& faces);
// ...with the faces round those corners looked for among `around` (it must hold every face that has one of them; it
// may hold more) instead of in the mesh's adjacency, which then need not be built again after the mesh changed.
std::unordered_map<uint64_t, Vec3> smoothVertexNormals(const Mesh& m, const std::vector<Id>& faces, const std::vector<Id>& around);
inline uint64_t vertexFaceKey(Id v, Id f) { return (uint64_t(uint32_t(v)) << 32) | uint32_t(f); }
// Each shown face's triangles, wound round its front (empty for dead and hidden faces).
std::vector<std::vector<std::array<Id, 3>>> triangulateFaces(const Mesh& m);
std::vector<std::array<Id, 3>> faceTriangles(const Mesh& m, Id f);   // (one face's)
// What the materials make of the mesh's surface; false when they make nothing.
bool generateMeshSurface(const Mesh& m, const std::vector<Material>& materials, const std::vector<std::vector<std::array<Id, 3>>>& faceTris,
                         const std::unordered_map<uint64_t, Vec3>& smoothN, const std::function<const HeightImage*(Id)>& height,
                         SurfaceOut& out);
// The same for some of the faces only (faceTris: by face, as above; only theirs are read). What it makes is the same
// as for the whole mesh, face for face (seeds come from places, never from face numbers), save that relief meets the
// faces left out as it meets a face that doesn't move, and the limits are `lim`'s.
bool generateMeshSurface(const Mesh& m, const std::vector<Material>& materials, const std::vector<Id>& faces,
                         const std::vector<std::vector<std::array<Id, 3>>>& faceTris, const std::unordered_map<uint64_t, Vec3>& smoothN,
                         const std::function<const HeightImage*(Id)>& height, SurfaceOut& out, const SurfaceLimits& lim);
// Whether any material makes geometry (relief, layers, things, or a shader's cuts): else there is no surface to make.
bool materialsMakeSurface(const std::vector<Material>& materials);

} // namespace animus
