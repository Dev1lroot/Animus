// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - the Material Brush's paint as pictures lying on the faces (masks), so a single face can take paint as fine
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
#include <atomic>
#include <climits>
#include <cmath>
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

constexpr size_t kMaskTexels = size_t(kMaskTile) * kMaskTile;
constexpr size_t kMaskTileBytes = kMaskTexels * 4;

struct MaskTile {
    // By material slot k: how much of FaceMask::mats[k] shows at each texel, rows of kMaskTile from y = 0 (0 .. 255,
    // the slots together at most 255). Empty while none of it is on the tile: a face mostly takes one material, and
    // the slots it does not use then cost nothing (drawn and saved as the RGBA they make: coverRGBA).
    std::array<std::vector<uint8_t>, kMaskSlots> planes;
    // RGBA by texel, its alpha straight (not multiplied in): the colour painted over the materials. Empty while no
    // colour was painted on the tile (as if all of it were transparent): most paint is materials only, and this
    // halves what a tile holds.
    std::vector<uint8_t> color;
    uint64_t revision = 0;   // a new number each time it is changed (drawn again: sent to the GPU again)
    // what is painted on it (summarize()): bit k, material slot k somewhere; kMaskHasColour, a colour somewhere. The
    // renderer reads this, not the texels, each time it lays the tile out.
    uint8_t has = 0;

    uint8_t cover(size_t texel, int k) const { return planes[k].empty() ? 0 : planes[k][texel]; }
    // slot k's texels, made (none of it) if it had none
    uint8_t* slotWritable(int k) {
        if (planes[k].empty()) planes[k].assign(kMaskTexels, 0);
        return planes[k].data();
    }
    // n texels from `texel` as RGBA (channel k: slot k), and back
    void coverRGBA(size_t texel, size_t n, uint8_t* out) const;
    void setCoverRGBA(size_t texel, size_t n, const uint8_t* in);
    // the bytes its texels take
    size_t bytes() const;
    bool hasColour() const { return !color.empty(); }
    const uint8_t* colorData() const { return color.empty() ? nullptr : color.data(); }
    // its colour's texels, made (transparent) if it had none
    uint8_t* colorWritable() {
        if (color.empty()) color.assign(kMaskTileBytes, 0);
        return color.data();
    }
    // `has` worked out again from the texels; slots and a colour plane left empty go
    void summarize();
    bool empty() const;
};
constexpr uint8_t kMaskHasColour = 1u << 4;

using MaskTileKey = std::pair<int, int>;   // (x, y): the tile's texels are [x * kMaskTile, (x + 1) * kMaskTile) ...

struct FaceMask {
    // where a point is on the mask, in texels: ((p - origin) . u, (p - origin) . v). u and v lie in the face's
    // plane, square to each other, each as long as the texels in a metre.
    Vec3 origin, u, v;
    std::array<int32_t, kMaskSlots> mats{-1, -1, -1, -1};
    std::map<MaskTileKey, std::shared_ptr<const MaskTile>> tiles;

    Vec2 texel(const Vec3& p) const { return {(p - origin).dot(u), (p - origin).dot(v)}; }
    // the point on the plane at texel coordinates (x, y) (u and v need not be square to each other: a mask moved
    // by a stretch has them leaning)
    Vec3 point(double x, double y) const {
        const double uu = u.length2(), uv = u.dot(v), vv = v.length2(), det = uu * vv - uv * uv;
        if (std::fabs(det) < 1e-300) return origin + u * (x / uu) + v * (y / vv);
        return origin + u * ((x * vv - y * uv) / det) + v * ((y * uu - x * uv) / det);
    }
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

// A face's mask made as small as it can be, without changing what shows: the tiles the face (its outline `corners`)
// does not reach are dropped, those left are laid out again from the corner of the face's box (whole texels moved:
// nothing is resampled), and colour planes left transparent go. Null when nothing of it is left. Masks made before
// the Material Brush kept to its faces held up to five times the tiles they needed.
std::shared_ptr<const FaceMask> compactedMask(const FaceMask& mask, const std::vector<Vec3>& corners);
// Every face's mask in m compacted (compactedMask). Returns the tiles before and after.
std::pair<size_t, size_t> compactMasks(Mesh& m);

// ---- in a file: a face's mask as Forma writes it. Forma's NativeFormat and Spatia's readers each read their own
// JSON and decode their own pictures; what the tiles are made of, and what is kept, is decided here, once. ----
// The file holds its frame (origin, u, v), its materials (mats), its tiles' keys ([x, y] each), and the tiles in
// pictures of up to kMaskPictureTiles, kMaskPictureAcross a row in the keys' order: a tile in a picture is a column of
// its materials' channels (RGBA: channel k, slot k) above its colour, kMaskTile x 2 kMaskTile.
constexpr int kMaskPictureAcross = 32, kMaskPictureTiles = 1024;
// A model's paint, all told, as it is read: the bytes of its tiles' texels (MaskTile::bytes) once compacted. 1 GiB:
// some 260000 tiles of one material each (65000 m² painted at 128 texels a metre); past it, what does not fit is left
// out (a model from someone else may say anything).
constexpr size_t kMaxMaskBytes = size_t(1) << 30;
inline size_t maskPictureCount(size_t tiles) { return (tiles + kMaskPictureTiles - 1) / kMaskPictureTiles; }
// picture p of a mask of `tiles` tiles: the tiles on it, and its size
inline int maskPictureTiles(size_t tiles, size_t p) {
    const size_t first = p * kMaskPictureTiles;
    return first >= tiles ? 0 : (int)std::min<size_t>(kMaskPictureTiles, tiles - first);
}
inline void maskPictureSize(int n, int& w, int& h) {
    w = kMaskTile * std::min(n, kMaskPictureAcross);
    h = 2 * kMaskTile * ((n + kMaskPictureAcross - 1) / kMaskPictureAcross);
}
// Picture p of the mask: RGBA rows from the top, w x h (maskPictureSize), transparent where nothing is painted.
std::vector<uint8_t> maskPicture(const FaceMask& mask, size_t p, int& w, int& h);
// A mask's frame as read: null if it can't be one (u or v too short or too long, not finite). Materials past
// `materials` (those the model has) are none.
std::shared_ptr<FaceMask> maskFromFrame(const Vec3& origin, const Vec3& u, const Vec3& v, const std::array<int, kMaskSlots>& mats,
                                        int materials = INT_MAX);
// A key the file got wrong (not two whole numbers): its tile is skipped.
constexpr MaskTileKey kNoMaskKey{INT_MIN, INT_MIN};
// Picture p's tiles read into mask (keys: all the mask's, in the file's order): rgba rows from the top, rowBytes
// apart. A tile with nothing on it is left out; a colour plane is kept only for a tile with some colour on it. False
// if the picture is not the size it should be (then nothing of it is read).
bool readMaskPicture(FaceMask& mask, const std::vector<MaskTileKey>& keys, size_t p, const uint8_t* rgba, int w, int h, size_t rowBytes);
// What a model's masks may still take as they are read (kMaxMaskBytes), shared by the threads reading them.
struct MaskBudget {
    std::atomic<size_t> left{kMaxMaskBytes};
    std::atomic<bool> over{false};   // (some of the paint was left out)
    bool take(size_t bytes);
};
// A mask read whole, made ready to keep: as small as it can be for its face (compactedMask; corners: the face's
// outline, none to keep it as it is), its bytes taken from the budget. Null if nothing of it is left, or it does not
// fit in what the budget has left (budget.over says so).
std::shared_ptr<const FaceMask> finishedMask(const std::shared_ptr<FaceMask>& mask, const std::vector<Vec3>& corners, MaskBudget& budget);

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

//
// Pages come in two kinds. Most faces are painted with one material: their tiles go on pages of a byte a texel,
// holding that material's slot alone (a quarter of what four channels take; the shader reads it as the layer's own
// channel: uMaskOne). A face holding more goes on pages of four (RGBA, channel k slot k). Colour, where some was
// painted, is on a page of its own beside the cover, RGBA; a page with none on it has none.
// The slot a face's mask's tiles all hold, if they hold one at most (k; 0 when none): its tiles go on pages of one.
// -1: they hold more than one.
int maskOneSlot(const FaceMask& mask);
// A tile's cell on a page: kMaskCell² texels, its neighbours' edges round it (maskTileWithBorder). colour: its colour
// (RGBA); else slot >= 0: that slot's channel alone (a byte a texel), -1: the four (RGBA).
void maskCell(const FaceMask& mask, const MaskTileKey& key, bool colour, int slot, uint8_t* out);

// The masks of a model laid out once (a game's: what does not change): pages and index, filled as faces are added.
struct MaskAtlas {
    struct Page {
        bool one = false;              // a byte a texel (the one slot of the faces on it), else RGBA
        std::vector<uint8_t> cover;    // kMaskPageSize² texels
        std::vector<uint8_t> color;    // kMaskPageSize² RGBA; empty while no tile on it has a colour
    };
    std::vector<Page> pages;
    std::vector<uint8_t> index;        // RGBA, whole rows kMaskIndexWidth wide
    int used = 0;                      // (texels of the index)
    int filling[2] = {-1, -1}, filled[2] = {0, 0};   // (by kind, four or one: the page being filled, its cells used)
    // a face's tiles on one page: its run of the index, its box of tiles, what is painted there
    struct Region {
        int page = 0, base = 0, w = 0, h = 0, x0 = 0, y0 = 0;
        bool has[kMaskSlots] = {};   // (a material slot painted somewhere on them)
        bool colour = false;         // (a colour painted somewhere on them)
        bool one = false;            // (its page is of one slot, a byte a texel: maskOneSlot)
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
