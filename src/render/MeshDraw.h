// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// What a mesh's faces are drawn as, before the GPU: Forma's and Spatia's alike. Its faces in triangles, smoothed
// across soft and smooth edges, textured as Forma lays them out, in their materials' colours; the Material Brush's
// paint over them (painted layers and the masks' layers); what the materials' surfaces make (relief, grass layers,
// grass cards, strewn things). No GL calls: each program puts the vertices in its own buffers (Forma: Z up as they
// are; Spatia: Y up, by material) and draws them with the shared shading (render/Shading.h).

#include "core/Animus.h"
#include "core/Material.h"
#include "core/Math.h"
#include "core/Mesh.h"
#include "core/PaintMask.h"
#include "core/SurfaceGen.h"

#include <functional>
#include <vector>

namespace animus {

// One corner of a triangle (three a triangle, wound round its front).
struct DrawVertex {
    Vec3 p, n;               // the mesh's own coordinates; n towards the front
    Vec2 uvF, uvB;           // the texture's place on the front and the back
    Color colF, colB;        // the colours (a painted layer's alpha: how much of it shows; colB.a < 0: a back with nothing on it)
    float surf[4] = {0, 0, 0, 0.5f};   // what a surface made it: layer, part, seed (a cut vertex: pinned), height
    float cover = 1;         // a painted layer: how much of it shows here (also in colF.a and colB.a)
    Id face = kNone;         // the face it is drawn for
    Id vertex = kNone;       // the mesh's vertex it is (kNone: made by a surface)
    // a mask's layer (DrawBatch::mask): its texel from the corner of its tiles' box, the slot that is its material,
    // the slots up to it (maskBelow[0] < 0: it is the colour painted over them), its run of the index (first, across,
    // down, 0)
    float maskUv[2] = {0, 0}, maskSel[4] = {0, 0, 0, 0}, maskBelow[4] = {0, 0, 0, 0}, maskRegion[4] = {0, 0, 0, 0};
};

// Triangles drawn alike.
struct DrawBatch {
    // when it is drawn: 0 opaque faces, 1 things on surfaces, 2 grass cards, 3 surfaces' layers, 4 painted layers
    // (and the masks'), 5 see-through faces
    int phase = 0;
    Id matFront = kNone, matBack = kNone;   // the materials whose pictures or shading it needs (kNone: by colour only)
    bool texFront = false, texBack = false; // its material has a picture
    bool advFront = false, advBack = false; // that side is physically based (Material::advanced)
    bool transparent = false;
    bool paint = false;      // a Material Brush layer, blended over the faces below
    bool shell = false;      // a surface's layers or grass cards: alpha tested, cast no shadow
    // what a surface made of it (a world's level of detail goes by it: SceneRenderer::setDetailReach): 0 none,
    // 1 its layers (the colour seen from afar: always drawn), 2 grass cards, 3 strewn things
    int surfaceKind = 0;
    bool oneSided = false;   // drawn on its front only
    bool bothSides = false;  // drawn once, not culled (grass cards)
    bool cutout = false;     // a cut-out material on a side
    bool mask = false, maskColour = false;  // a mask's layer (its material's, or the colour's), from its page
    int maskPage = -1;
    std::vector<DrawVertex> verts;
};

struct MeshDrawSource {
    const Mesh* mesh = nullptr;
    const std::vector<Material>* materials = nullptr;
    Color frontColor = defaultFrontColor(), backColor = defaultBackColor();   // a side with no material
    bool surfaces = true;    // what the materials' surfaces make (relief, layers, strewn things)
    SurfaceLimits limits;
    std::function<const HeightImage*(Id material)> heightOf;   // a material's height map, read (relief)
    // where a face's mask tiles are (MaskAtlas::add, or a program's own pages); null: masks are not drawn
    std::function<std::vector<MaskAtlas::Region>(Id face, const FaceMask&)> placeMask;
    // Forma's bone weight heat map: every face's colour (vertex kNone: the face's; else a corner's, false to keep the
    // face's). Set, materials are not used for the faces, no surface and no mask is drawn.
    std::function<bool(Id face, Id vertex, Color& c)> heat;
};

struct MeshDraw {
    // the batches: the faces' and surfaces' first, in phase order, then the masks' layers (phase 4)
    std::vector<DrawBatch> batches;
    // each face drawn: the corners of its triangles (x y z each), as drawn
    std::vector<std::pair<Id, std::vector<float>>> faceTris;
};

// faces: those to draw; around: those that may share a corner with them (smooth normals, relief meeting its
// neighbours), them included. Empty `around`: the faces themselves.
MeshDraw buildMeshDraw(const MeshDrawSource& src, const std::vector<Id>& faces, const std::vector<Id>& around = {});
// every live face of the mesh
MeshDraw buildMeshDraw(const MeshDrawSource& src);
// Only the masks' layers of faces (those with paint), as buildMeshDraw makes them: what a Material Brush stroke changes
// (Mesh::LocalChange::masksOnly), made again without the faces under them. faceTris is left empty.
MeshDraw buildMaskDraw(const MeshDrawSource& src, const std::vector<Id>& faces, const std::vector<Id>& around = {});

} // namespace animus
