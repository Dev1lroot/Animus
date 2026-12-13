// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - moving a texture over its faces: an affine change of a face side's
// texture coordinates (move, resize, rotate, skew, mirror).
#pragma once

#include "Mesh.h"

namespace animus {

// (x, y) -> (a x + b y + e, c x + d y + f)
struct UvAffine {
    double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
    Vec2 apply(const Vec2& p) const { return {a * p.x + b * p.y + e, c * p.x + d * p.y + f}; }
    double det() const { return a * d - b * c; }
    UvAffine inverse() const; // identity if singular
    static UvAffine translate(double dx, double dy);
    static UvAffine scaleAbout(const Vec2& c, double sx, double sy);
    // x moves by k * (y - anchor y) (alongU), or y by k * (x - anchor x).
    static UvAffine shearAbout(const Vec2& anchor, double k, bool alongU);
};

// The side's mapping as an explicit one, also when it uses the default projection.
TexMap explicitTexMap(const Face& f, bool frontSide, const Material* m);
// The map under which the texture appears moved by `moved` (in its own texture
// coordinates): what showed at uv now shows where moved(uv) lay. False if `moved`
// or the map is singular; the map is then left as it was.
bool moveTexMap(TexMap& map, const UvAffine& moved);

// One texture map over several faces, as if they were one surface: the faces are unfolded flat across the
// edges they share (from the first, whose mapping stays as it is), so the texture runs on over every edge
// without a break. Where the faces close around (the inside of a hole, a ring, a band around a rounded box),
// the texture is turned to run around and its tile stretched a little so a whole number of tiles goes around:
// no seam where it meets itself. Both sides of each face get the map. `materials` gives the tile sizes.
struct SharedUvResult {
    int faces = 0;        // faces given the shared map
    int surfaces = 0;     // separate pieces among them (each unfolded on its own)
    int tilesAround = 0;  // closed around: how many tiles go around (0: open)
    int tilesAround2 = 0; // closed around a second way (a torus): how many tiles that way
};
SharedUvResult shareTextureMap(Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials);

// How a texture is laid over faces (Texture > Map Texture). The texture has a frame in 3D, turned by
// rotationDegrees (about X, then Y, then Z): its right (X), its up (Z) and the way it looks (Y).
//   Surface: one surface, as shareTextureMap, but from the largest face with the texture upright in the frame;
//            unfolded across the edges, then relaxed: joined along every edge (also over curves that do not unfold
//            flat, where it is stretched a little instead), with wrap-around seams only where it closes round.
//   Planar:  projected straight through along the frame's Y onto every face.
//   Box:     each face projected along the frame axis it faces most.
struct TextureProjection {
    enum Mode { Surface, Planar, Box };
    Mode mode = Surface;
    Vec3 rotationDegrees;
    double scale = 1;       // tiles this many times their material's size
    bool keepFirst = false; // Surface: from the first face, keeping its own mapping (no frame, no scale)
};
SharedUvResult mapTexture(Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials, const TextureProjection& opt);
// The worst break of the texture over the edges between these faces (in tiles, whole tiles not counted), and the
// worst stretch of it on one face (1: none; 2: twice as long one way as the other).
double textureSeamGap(const Mesh& m, const std::set<Id>& faces, const std::vector<Material>& materials, double* worstStretch = nullptr);
// A side's map for another material: an explicit (not shared) one dropped, a shared one rescaled to the new
// material's tile size (from the old one's).
void retileSide(FaceSide& s, const Material* from, const Material* to);

// A texture map within one plane: world position <-> texture coordinates.
class PlaneTexMap {
public:
    // False if the texture is seen edge-on from this plane.
    bool set(const TexMap& map, const Vec3& normal, const Vec3& pointOnPlane);
    Vec2 uvAt(const Vec3& p) const;
    Vec3 pointAt(const Vec2& uv) const;
    // Rotation by `angle` in the plane, as seen in texture coordinates, about uv c.
    UvAffine rotationAbout(const Vec2& c, double angle) const;
    // Angle of p seen from uv c, in the plane.
    double angleOf(const Vec2& c, const Vec3& p) const;
    // World length of one texture repeat along u and along v.
    double lengthU() const;
    double lengthV() const;

private:
    TexMap map_;
    Vec3 e1_, e2_, on_;
    double m_[4] = {1, 0, 0, 1}; // plane (x, y) -> uv, linear part
    double t_[2] = {0, 0};       // uv of the plane's origin point
};

} // namespace animus
