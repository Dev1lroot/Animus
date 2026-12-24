// SPDX-License-Identifier: AGPL-3.0-or-later
// The binary .forma (version 4; FORMATS.md): a body's JSON without its geometry, and each mesh as columns of numbers.
//
//   89 'F' 'O' 'R' 'M' 'A' 0D 0A, u32 version (4), u32 number of chunks, then the chunks:
//   char[4] what, u32 zero, u64 length, the bytes, zeros up to a multiple of 8
//     "JSON"  the body as version 3 has it, but where a mesh's "vertices", "edges", "faces", "paint" and "nextCurve"
//             were, "mesh": n, the number of its MESH chunk; its faces' Material Brush paint in "masks":
//             [[face, {...}], ...]
//     "MESH"  one mesh (packMesh)
//   (others: skipped by whoever doesn't know them)
//
// All little-endian. Forma and Spatia both read it here; the bytes come from other people, so nothing in them is trusted.
#pragma once

#include "Mesh.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace animus {

constexpr uint32_t kBodyVersion = 4;

struct BodyFile {
    std::string_view json;                  // (views of the bytes read)
    std::vector<std::string_view> meshes;
};

bool isBodyFile(std::string_view bytes);    // (the binary one: by its first bytes)
bool readBodyFile(std::string_view bytes, BodyFile& out, std::string* error = nullptr);
std::string writeBodyFile(std::string_view json, const std::vector<std::string_view>& meshes);

// How many of each a mesh chunk says it has (checked against its length).
struct MeshCounts {
    uint32_t vertices = 0, edges = 0, faces = 0;
};
bool packedCounts(std::string_view bytes, MeshCounts& out);
// A mesh's shape: what is alive, in order (its faces' masks are the caller's). Exact: every number as it was.
std::string packMesh(const Mesh& m);
// Reads it into m. Edges and faces that make no sense are left out; faces: each face's id by its number in the file
// (kNone: left out). False (m empty): the bytes are not whole.
bool unpackMesh(std::string_view bytes, Mesh& m, std::vector<Id>* faces = nullptr, std::string* error = nullptr);

} // namespace animus
