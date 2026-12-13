// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - the Texture Brush's paint as pictures lying on the faces (masks), so a single face can take paint as fine
// as its picture, whatever its size: a path across a big floor, graffiti on one wall. No Qt: Spatia builds this
// file with the rest of Forma's core, and draws the masks as Forma does.
//
// A face's mask is a grid of texels on its plane (density of them a metre), kept in tiles of kMaskTile x kMaskTile
// texels made only where it was painted. A texel holds how much of each of four materials shows there (the face's
// mask names them: what is not painted shows the face's own material) and, over them, a colour with its opacity.
// Tiles are shared (between undo steps, copies of the face): what changes one makes a new one.
#pragma once

#include "Math.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace animus {

using Id = int32_t;
class Mesh;

constexpr int kMaskTile = 64;            // texels along a tile's side
constexpr double kMaskDensity = 128;     // texels a metre, unless the model says otherwise
constexpr int kMaskSlots = 4;            // materials a face's mask holds

struct MaskTile {
    // RGBA by texel, rows of kMaskTile from y = 0: channel k is how much of FaceMask::mats[k] shows (0 .. 255,
    // together at most 255)
    std::array<uint8_t, kMaskTile * kMaskTile * 4> cover{};
    // RGBA by texel, its alpha straight (not multiplied in): the colour painted over the materials
    std::array<uint8_t, kMaskTile * kMaskTile * 4> color{};
    uint64_t revision = 0;   // a new number each time it is changed (drawn again: sent to the GPU again)
    bool empty() const;
};

using MaskTileKey = std::pair<int, int>;   // (x, y): the tile's texels are [x * kMaskTile, (x + 1) * kMaskTile) ...

struct FaceMask {
    // where a point is on the mask, in texels: ((p - origin) . u, (p - origin) . v). u and v lie in the face's
    // plane, square to each other, each as long as the texels in a metre.
    Vec3 origin, u, v;
    std::array<int32_t, kMaskSlots> mats{-1, -1, -1, -1};
    std::map<MaskTileKey, std::shared_ptr<const MaskTile>> tiles;

    Vec2 texel(const Vec3& p) const { return {(p - origin).dot(u), (p - origin).dot(v)}; }
    // the point on the plane at texel coordinates (x, y)
    Vec3 point(double x, double y) const { return origin + u * (x / u.length2()) + v * (y / v.length2()); }
    double density() const { return u.length(); }
    // The geometry under it moved: by d, or by xf (and the mask with it).
    void translate(const Vec3& d) { origin += d; }
    void transform(const Mat4& xf);
};

// A face's mask carried along with its geometry: moved by d, or by xf (null stays null).
inline std::shared_ptr<const FaceMask> movedMask(const std::shared_ptr<const FaceMask>& m, const Vec3& d) {
    if (!m) return m;
    auto c = std::make_shared<FaceMask>(*m);
    c->translate(d);
    return c;
}
inline std::shared_ptr<const FaceMask> movedMask(const std::shared_ptr<const FaceMask>& m, const Mat4& xf) {
    if (!m) return m;
    auto c = std::make_shared<FaceMask>(*m);
    c->transform(xf);
    return c;
}

// What a stroke paints.
struct MaskBrush {
    Vec3 center;
    double radius = 1, hardness = 0.5;
    double amount = 0;               // 0 .. 1: how much it lays down at its centre this time
    enum Kind { Material, Colour, Erase } kind = Material;
    Id material = -1;                // Material: the material painted
    float color[3] = {1, 1, 1};      // Colour: the colour painted (0 .. 1 each)
};

// A stroke's own tiles (made or copied by it, shared with nothing else yet): changed where they are.
struct MaskOwned {
    std::set<const MaskTile*> ptrs;
    std::vector<std::shared_ptr<const MaskTile>> keep;
};
// Paints face f's mask where the brush (a sphere round its centre) reaches it, making the mask (density texels a
// metre) and its tiles as needed; tiles not `owned` are copied before they change. False when nothing changed;
// else [mn, mx] grows by the face's corners.
bool paintFaceMask(Mesh& m, Id f, const MaskBrush& b, double density, MaskOwned& owned, Vec3& mn, Vec3& mx);

// A tile and its neighbours' edges, as a picture of (kMaskTile + 2) texels a side, for drawing it smoothly (each
// texel blends into its neighbours, also across the tiles' edges): RGBA, rows from y = -1. cover: the materials'
// channels, else the colour.
void maskTileWithBorder(const FaceMask& mask, const MaskTileKey& key, bool cover, uint8_t* out);

// How much of material slot `k` shows at a texel, as it is drawn over those below it (materials in id order, as
// the vertex-painted layers): a texel's channels, which of them hold materials up to slot k's (below[i]).
inline float maskLayerAlpha(const float c[4], int k, const bool below[4]) {
    float sum = 0, cum = 0;
    for (int i = 0; i < 4; ++i) {
        sum += c[i];
        if (below[i]) cum += c[i];
    }
    cum += std::max(0.0f, 1.0f - sum);
    return cum > 1e-6f ? c[k] / cum : 0.0f;
}

// ---- drawing masks: tiles on pages, found through an index ----
// A page holds kMaskPageCells x kMaskPageCells cells, each a tile with a texel round it (maskTileWithBorder). A
// face's tiles on a page are found through its run of the index: a texel a tile of the box of them there, row by
// row (r, g: the tile's cell across and down, a: 255 when there is one), in a picture kMaskIndexWidth wide. A layer
// is drawn over the face's own triangles: each corner gives its texel from the box's corner, and the run (first,
// across, down); the shader finds the tile, its cell, and samples the page there (as Forma's renderer does).
constexpr int kMaskPageCells = 32;
constexpr int kMaskCell = kMaskTile + 2;
constexpr int kMaskPageSize = kMaskPageCells * kMaskCell;   // 2112
constexpr int kMaskIndexWidth = 1024;

// The masks of a model laid out once (a game's: what does not change): pages and index, filled as faces are added.
struct MaskAtlas {
    std::vector<std::vector<uint8_t>> cover, color;   // by page: kMaskPageSize² RGBA (the materials' channels, the colour)
    std::vector<uint8_t> index;                       // RGBA, whole rows kMaskIndexWidth wide
    int cells = 0, used = 0;                          // (cells on the pages, texels of the index)
    // a face's tiles on one page: its run of the index, its box of tiles, what is painted there
    struct Region {
        int page = 0, base = 0, w = 0, h = 0, x0 = 0, y0 = 0;
        bool has[kMaskSlots] = {};   // (a material slot painted somewhere on them)
        bool colour = false;         // (a colour painted somewhere on them)
    };
    std::vector<Region> add(const FaceMask& mask);
    int indexRows() const { return int(index.size() / (size_t(kMaskIndexWidth) * 4)); }
};
// A corner of a face's layer drawn over region r: its texel from the corner of the region's box.
inline void maskCornerTexel(const FaceMask& mask, const MaskAtlas::Region& r, const Vec3& p, float out[2]) {
    const Vec2 t = mask.texel(p);
    out[0] = float(t.x - double(r.x0) * kMaskTile), out[1] = float(t.y - double(r.y0) * kMaskTile);
}

} // namespace animus
