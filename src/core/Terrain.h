// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - terrain sculpting (Mountain / Pit / Flatten brushes).
//
// Faces under the brush are converted into a triangle mesh joined by soft,
// smooth edges; triangles are bisected (longest edge first) whenever an edge
// gets longer than the brush's detail length, so the surface stays smooth
// while it is pulled. Vertices shared with untouched n-gon faces stay put, so
// those faces remain planar.
#pragma once

#include "Mesh.h"

#include <algorithm>
#include <vector>

namespace animus {

// Surface: paints a surface (a surfaceOnly material: grass, stones ... Material.h) at a density and a size, over
// what is painted already. Water: digs a pond or a pool, its floor flat `depth` under where the stroke started.
enum class TerrainMode { Raise, Lower, Flatten, Paint, Surface, Water };

struct TerrainBrush {
    double radius = 1.0;   // meters
    double force = 0.10;   // meters per second of holding, at the brush centre
    double hardness = 0.5; // 0 = soft bell, 1 = flat top with a sharp rim
    // Most triangle edges per meter (0 = automatic): limits how finely the
    // surface is subdivided, for lighter models.
    double density = 0;
    // Target edge length of the generated triangles.
    double detail() const { return std::max({radius / 8.0, density > 0 ? 1.0 / density : 0.0, 1e-3}); }
};

// Strength of the brush (0..1) at distance d from its centre.
double terrainFalloff(double d, double radius, double hardness);

// Splits face f into triangles joined by soft, smooth edges (materials,
// texture mappings and the front side carry over). f itself becomes the first
// triangle. Returns the triangles; a triangle face returns {f}.
std::vector<Id> triangulateFace(Mesh& m, Id f);

// Adds `amount` (0..1) of material `mat` to a vertex's painted textures,
// fading the others; mat == kNone fades everything (erases). Surfaces painted
// there (overlay[material] != 0) are neither faded nor counted.
void paintVertex(Vertex& v, Id mat, double amount, const std::vector<char>* overlay = nullptr);
// Moves a vertex's share of surface `surface` `amount` (0..1) of the way to `density` (0..1; 0 erases it), and its
// size the same way to `scale`. Other paint stays as it is.
void paintSurfaceVertex(Vertex& v, Id surface, double amount, double density, double scale);

// Brush direction at a surface point: the area-weighted normal of the faces
// under the brush, on the side of `toViewer`.
Vec3 terrainNormal(const Mesh& m, const Vec3& center, Id face, const Vec3& toViewer, double radius);
// The vertical axis on the side of n (up for horizontal or upright surfaces).
inline Vec3 terrainVertical(const Vec3& n) { return n.z < -1e-9 ? Vec3(0, 0, -1) : Vec3(0, 0, 1); }

// One press-and-hold stroke. The direction (and the Flatten height) are taken
// where the stroke starts and kept while the brush is dragged around.
class TerrainStroke {
public:
    TerrainStroke(TerrainMode mode, const TerrainBrush& brush) : mode_(mode), brush_(brush) {}

    // Starts on surface point `hit` of `face`. False if there is nothing to sculpt.
    bool begin(Mesh& m, const Vec3& hit, Id face, const Vec3& toViewer);
    // Applies the brush centred at the surface point `center` for dt seconds.
    void apply(Mesh& m, const Vec3& center, double dt);
    // Splits edges stretched by the last application.
    void finish(Mesh& m, const Vec3& center);

    const Vec3& direction() const { return dir_; }
    // Material the Paint mode lays down (kNone erases painted textures).
    void setPaintMaterial(Id mat) { paintMat_ = mat; }
    // Which materials are surfaces (by material id): painting textures leaves them be.
    void setOverlay(std::vector<char> overlay) { overlay_ = std::move(overlay); }
    // Surface mode: the density (0..1, 0 erases) and size painted.
    void setSurfacePaint(double density, double scale) { surfDensity_ = density, surfScale_ = scale; }
    // Paint mode: paints a colour instead of the material (over everything painted), and how many texels a metre
    // a face's paint has when it is first painted (PaintMask.h).
    void setPaintColour(bool on, float r = 1, float g = 1, float b = 1) { paintColour_ = on, colour_[0] = r, colour_[1] = g, colour_[2] = b; }
    void setMaskDensity(double d) { maskDensity_ = std::clamp(d, 4.0, 1024.0); }
    // Water mode: how deep its floor is under where the stroke started.
    void setWaterDepth(double d) { waterDepth_ = d; }
    // Changes radius/force/hardness for the rest of the stroke.
    void setBrush(const TerrainBrush& b) { brush_ = b; }
    // Overrides the brush direction (e.g. locked to the vertical axis).
    void setDirection(const Vec3& d) { dir_ = d.normalized(); }
    const Vec3& origin() const { return origin_; }

private:
    // Each step works only near the brush: what it needs of the whole mesh (which faces meet at an edge, which
    // vertices n-gons use) is gathered once a stroke and kept up to date by the step itself, and what it changes is
    // told to the mesh as a local change (Mesh::endLocalChange), so the view rebuilds only that.
    void sync(const Mesh& m);   // gathers it again if the mesh was changed by something else
    void startStep(Mesh& m);
    void endStep(Mesh& m);
    void grow(const Vec3& p);
    void growFace(const Mesh& m, Id f);
    void countFace(const Mesh& m, Id f, int d);
    // 0: no face uses the vertex, 1: only triangles do (it may move), 2: an n-gon does (it stays put).
    int movable(Id v) const { return v >= (Id)faceUse_.size() || !faceUse_[v] ? 0 : ngonUse_[v] ? 2 : 1; }
    void refine(Mesh& m, const Vec3& c, Id forceFace = kNone);
    void buildAdjacency(const Mesh& m);
    void shareTextureAxis(Mesh& m, Id start);
    void paint(Mesh& m, const Vec3& c, double dt);
    void refineEdge(Mesh& m, Id e, int depth);
    void bisect(Mesh& m, Id e);
    Id longestEdge(const Mesh& m, Id f) const;
    bool isTri(const Mesh& m, Id f) const;

    TerrainMode mode_;
    TerrainBrush brush_;
    Vec3 dir_ = Vec3(0, 0, 1), origin_;
    std::vector<std::vector<Id>> edgeFaces_;
    std::vector<int> faceUse_, ngonUse_;   // by vertex: how many faces, how many n-gons use it
    std::vector<Id> ngons_;                // the n-gon faces (not yet made triangles)
    uint64_t syncedRevision_ = 0;          // the mesh as this stroke last left it
    Vec3 dmn_, dmx_;                       // this step's change
    bool changed_ = false, topology_ = false;
    bool masksOnly_ = false;               // this step changed only faces' masks (the Material Brush)
    int splitBudget_ = 0;
    Id paintMat_ = kNone;
    std::vector<char> overlay_;
    double surfDensity_ = 1, surfScale_ = 1, waterDepth_ = 1.2;
    bool paintColour_ = false;
    float colour_[3] = {1, 1, 1};
    double maskDensity_ = kMaskDensity;
    MaskOwned owned_;
};

} // namespace animus
