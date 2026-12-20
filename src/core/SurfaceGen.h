// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - what a material makes of a surface besides its look (Material.h, SurfaceSpec): relief, layers and
// scattered things, as triangles. No Qt: Spatia builds this file with the rest of Forma's core, so a level shows the
// same stones, the same grass and the same rocks in Forma, in Materia's preview and in Spatia.
//
// Everything comes from the material's numbers and seeds, and from where things are on the face (a grid of cells on
// the face's plane, each with its own hashed numbers), never from the order things are drawn in: the same file gives
// the same surface wherever it is opened.
//
//  * relief: the faces of a mesh whose material moves them (by its Height map, or a pattern) are cut finely and
//    the cuts moved along the surface's normal. Cuts follow the longest edges, and an edge is cut for every triangle
//    that has it, so neighbours stay joined (no cracks). Where the moved surface meets a face that doesn't move, or
//    a hard edge, it stays put (no gaps there either); across soft and smooth edges it carries on.
//  * layers: copies of the surface lifted a little above it, one over the other (s.layer 0 .. 1 in the shader).
//  * things: rocks, pebbles, tufts of grass, strewn over cells of the face's plane.
// Painted materials (the Material Brush) count by their weight: relief mixes, layers and things thin out.
#pragma once

#include "Material.h"
#include "Math.h"

#include <array>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace animus {

// A picture's brightness (a Height map), sampled as the GPU samples it: wrapping round, v = 0 the bottom row.
struct HeightImage {
    int w = 0, h = 0;
    std::vector<float> v;   // rows from the bottom, 0 .. 1
    bool valid() const { return w > 0 && h > 0 && v.size() == size_t(w) * size_t(h); }
    float at(double u, double vv) const;
};

// Numbers that are the same on every machine (integer hashing, no sin()).
double surfaceHash(uint32_t seed, int64_t a, int64_t b, int64_t c = 0);   // 0 .. 1
double surfaceNoise(uint32_t seed, double x, double y);                    // smooth, 0 .. 1
double surfaceFbm(uint32_t seed, double x, double y, int octaves = 4);     // 0 .. 1
// A pattern's height (0 .. 1) at (x, y), metres in the texture's own plane (Noise, Stones, Ripples).
double surfacePattern(const SurfaceSpec& s, double x, double y);

// A mesh as triangles, for the generator. Faces keep their numbers (the caller's).
struct SurfaceMeshIn {
    std::vector<Vec3> verts;
    std::vector<std::vector<std::pair<int, float>>> paint;   // by vertex (or empty): painted materials and weights
    // by vertex (or empty): the size painted with a material there, where it isn't 1 (the Surface Painter: tall
    // grass here, short there); what it strews is that much bigger
    std::vector<std::vector<std::pair<int, float>>> paintScale;
    struct Tri {
        int v[3];
        int face;
    };
    std::vector<Tri> tris;   // wound round the face's front
    struct FaceIn {
        Vec3 normal;         // its front
        int front = -1, back = -1;
    };
    std::vector<FaceIn> faces;
    // 0: not an edge (a diagonal of a face's triangles), 1: a soft or smooth edge, 2: a hard edge
    std::function<int(int a, int b)> edgeKind;
    // a vertex's normal on a face (smoothed as drawn), facing the face's front
    std::function<Vec3(int v, int face)> normal;
};

struct SurfaceMaterials {
    std::function<const SurfaceSpec*(int material)> spec;                                 // null: plain
    std::function<const HeightImage*(int material)> height;                               // null: no Height map
    std::function<Vec2(int face, bool front, int material, bool painted, const Vec3& p)> uv;   // its texture coordinates
    std::function<Vec2(int material)> tile;                                               // one tile's size, metres
    // a surface (Material::surfaceOnly): painted on, it only strews and grows; it doesn't take the place of the
    // material under it (that keeps all of its own things)
    std::function<bool(int material)> overlay;
    // metres between vertices for a material whose own shader moves its surface (displace(): Material.h's
    // shaderDisplaceDetail), 0 (or no function): it doesn't. Its faces are cut as relief is, but not moved here.
    std::function<double(int material)> displace;
};

struct SurfaceVertex {
    Vec3 p, n;           // where it is drawn, its normal (a relief vertex: the face's front side)
    Vec3 rest;           // where texture coordinates are taken (on the face as it was, for relief and layers)
    float layer = 0;     // 0 .. 1: the layer (layers), how high up a thing (things)
    float part = 0;      // 0 the surface, 1 a layer, 2 a thing, 3 a grass card (height: across it 0 .. 1, layer: up it)
    float seed = 0;      // 0 .. 1, a thing's own random number; a cut surface's vertex (part 0): 1 where it is pinned
                         // (the cut part's edge, a hard edge), which a shader's displace() reads as Vertex.pinned
    float height = 0.5f; // the surface's height here, 0 .. 1 (stones' tops near 1, the cracks between them near 0)
    float cover = 1;     // how much of its material is here (painted materials: their weight)
};

// Layers or things one material made on one side of one face.
struct SurfacePiece {
    enum Kind { Layers, Things };
    Kind kind = Layers;
    int face = -1;
    bool front = true;      // the side it is on
    int material = -1;
    bool painted = false;   // made by a painted material (its texture lies by the default projection)
    bool solid = true;      // walked on and into (rocks); layers and tufts are only seen
    Color tint;             // things: their scatter's tint (times the material's colour)
    bool smooth = true;     // shaded smoothly (pebbles, tufts, layers); rocks are faceted
    bool twoSided = false;  // (each triangle comes twice, the second wound the other way)
    // grass cards (grass, tufts): seen from both sides, each drawn once (no culling), lit as the ground beneath them
    // (their normal is its normal), blades cut out of them by the shader; only seen, cast no shadow
    bool cards = false;
    std::vector<SurfaceVertex> tris;   // three a triangle, wound to face outwards
};

struct SurfaceOut {
    // the faces given relief, cut finely: their vertices (shared by their triangles) and triangles by face
    std::vector<SurfaceVertex> verts;
    std::vector<std::vector<std::pair<int, float>>> paint;   // by verts: the painted weights there
    std::unordered_map<int, std::vector<std::array<uint32_t, 3>>> faceTris;
    std::unordered_map<int, bool> reliefFront;                // the side each moved face moved to (true: its front)
    std::vector<SurfacePiece> pieces;
    bool truncated = false;   // limits reached: less than asked was made
    size_t triangles() const;
};

struct SurfaceLimits {
    size_t maxReliefTris = 1500000;
    size_t maxThings = 40000;
    size_t maxPieceTris = 3000000;
    size_t maxCards = 600000;   // grass cards (two triangles each)
};

// The side of a face its surface is made on: the side whose own material makes one, else (only painted materials
// make it) the side that looks up.
bool surfaceSideFront(const SurfaceMeshIn::FaceIn& f, const SurfaceMaterials& mats);
// Something in the mesh makes geometry (else nothing to do).
bool surfaceNeeded(const SurfaceMeshIn& in, const SurfaceMaterials& mats);
void generateSurface(const SurfaceMeshIn& in, const SurfaceMaterials& mats, SurfaceOut& out, const SurfaceLimits& lim = {});

} // namespace animus
